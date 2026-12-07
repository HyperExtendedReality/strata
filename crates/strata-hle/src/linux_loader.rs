//! Clean-room Linux x86-64 PE32+ manual mapper (`mmap` / `mprotect` / DIR64
//! relocations / IAT binding / static TLS).
//!
//! On Windows, `loader.rs` delegates mapping to `LoadLibraryExW` so the OS
//! registers `.pdata` and TLS. On Linux, there is no native PE loader, so this
//! module maps PE32+ headers and sections directly into an executable/writable
//! address range, applies `IMAGE_REL_BASED_DIR64` relocations, binds imports
//! against Strata's HLE thunks (and named stubs), sets per-section page
//! protections (`PROT_READ` / `PROT_WRITE` / `PROT_EXEC`), and prepares the
//! entry point.
//!
//! The pure mapping, relocation, and IAT-binding helpers compile and are
//! unit-tested on all platforms (including Windows).

#[cfg(target_os = "linux")]
use std::path::PathBuf;

use thiserror::Error;

use crate::pe::{Pe64Info, PeError, parse_pe64, u32_at, u64_at};
use crate::thunks::{logged_unimplemented_stub, resolve_hle};

const REL_BASED_DIR64: u16 = 10;
const DIR_BASERELOC: usize = 5;
const DIR_IMPORT: usize = 1;
const DIR_TLS: usize = 9;
const OPT_NUM_DIRS: usize = 108;
const OPT_DIRS: usize = 112;

/// Parsed PE32+ static TLS template (`IMAGE_TLS_DIRECTORY64`) for Linux manual mapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinuxTlsTemplate {
    pub raw_data_rva: usize,
    pub raw_data_len: usize,
    pub zero_fill_size: usize,
    pub address_of_index_va: u64,
    pub callbacks_va: u64,
}

/// Parse the PE32+ `IMAGE_TLS_DIRECTORY64` from a relocated `image_buf`.
pub fn parse_tls_directory_in_buffer(
    raw: &[u8],
    image_buf: &[u8],
    actual_base: u64,
) -> Option<LinuxTlsTemplate> {
    let (tls_rva, tls_size) = data_directory(raw, DIR_TLS)?;
    let off = tls_rva as usize;
    if tls_size < 40 || off.checked_add(40)? > image_buf.len() {
        return None;
    }
    let start_va = u64::from_le_bytes(image_buf[off..off + 8].try_into().ok()?);
    let end_va = u64::from_le_bytes(image_buf[off + 8..off + 16].try_into().ok()?);
    let index_va = u64::from_le_bytes(image_buf[off + 16..off + 24].try_into().ok()?);
    let callbacks_va = u64::from_le_bytes(image_buf[off + 24..off + 32].try_into().ok()?);
    let zero_fill = u32::from_le_bytes(image_buf[off + 32..off + 36].try_into().ok()?) as usize;

    let raw_data_len = end_va.checked_sub(start_va)? as usize;
    let raw_data_rva = start_va.checked_sub(actual_base)? as usize;
    if raw_data_rva.checked_add(raw_data_len)? > image_buf.len() {
        return None;
    }
    Some(LinuxTlsTemplate {
        raw_data_rva,
        raw_data_len,
        zero_fill_size: zero_fill,
        address_of_index_va: index_va,
        callbacks_va,
    })
}

/// Materialize a fresh per-thread static TLS block from `template` and `image_buf`.
///
/// Fails with [`LinuxLoadError::TlsTooLarge`] instead of allocating when the
/// block (template + `SizeOfZeroFill`, which a corrupt image can set to 4 GiB
/// and which every thread would repeat) exceeds
/// [`crate::tls::MAX_TLS_BLOCK_BYTES`].
pub fn materialize_tls_block(
    template: &LinuxTlsTemplate,
    image_buf: &[u8],
) -> Result<Vec<u8>, LinuxLoadError> {
    let total = crate::tls::check_tls_block_size(template.raw_data_len, template.zero_fill_size)
        .map_err(|_| LinuxLoadError::TlsTooLarge {
            raw: template.raw_data_len,
            zero_fill: template.zero_fill_size,
            limit: crate::tls::MAX_TLS_BLOCK_BYTES,
        })?;
    let mut block = vec![0u8; total];
    let end = template.raw_data_rva.saturating_add(template.raw_data_len);
    if end <= image_buf.len() {
        block[..template.raw_data_len].copy_from_slice(&image_buf[template.raw_data_rva..end]);
    }
    Ok(block)
}

#[derive(Debug, Error)]
pub enum LinuxLoadError {
    #[error(transparent)]
    Pe(#[from] PeError),
    #[error(
        "static TLS block too large: {raw} template + {zero_fill} zero-fill bytes exceeds the {limit}-byte limit"
    )]
    TlsTooLarge {
        raw: usize,
        zero_fill: usize,
        limit: usize,
    },
    #[error("image size is zero")]
    EmptyImage,
    #[error("mmap allocation failed (errno {0})")]
    MmapFailed(i32),
    #[error("mprotect failed (errno {0})")]
    MprotectFailed(i32),
    #[error("section {name} out of bounds of mapped image")]
    SectionOutOfBounds { name: String },
    #[error("section {name} has truncated file data")]
    TruncatedSection { name: String },
    #[error(
        "image has no base relocations and cannot run at {actual:#x} (preferred {preferred:#x})"
    )]
    NotRelocatable { preferred: u64, actual: u64 },
    #[error("base relocations are malformed: {0}")]
    BadRelocations(&'static str),
    #[error("{} required import(s) unresolved: {}", .0.len(), .0.join(", "))]
    UnresolvedRequiredImports(Vec<String>),
}

/// Read `(rva, size)` of optional-header data directory `dir_index`.
fn data_directory(raw: &[u8], dir_index: usize) -> Option<(u32, u32)> {
    if raw.len() < 0x40 {
        return None;
    }
    let pe_off = u32_at(raw, 0x3c) as usize;
    let opt_off = pe_off.checked_add(24)?;
    let opt_size_off = pe_off.checked_add(20)?;
    let opt_size = u16::from_le_bytes(raw.get(opt_size_off..opt_size_off + 2)?.try_into().ok()?);
    let opt_end = opt_off.checked_add(usize::from(opt_size))?.min(raw.len());
    if opt_off.checked_add(OPT_NUM_DIRS + 4)? > opt_end {
        return None;
    }
    let num_dirs = u32_at(raw, opt_off + OPT_NUM_DIRS) as usize;
    if dir_index >= num_dirs {
        return None;
    }
    let off = opt_off
        .checked_add(OPT_DIRS)?
        .checked_add(dir_index.checked_mul(8)?)?;
    if off.checked_add(8)? > opt_end {
        return None;
    }
    let rva = u32_at(raw, off);
    let size = u32_at(raw, off + 4);
    (rva != 0 && size != 0).then_some((rva, size))
}

/// Copy PE headers and sections from `raw` into a zeroed `image_buf` of size
/// `info.size_of_image`.
pub fn map_sections_into(
    raw: &[u8],
    info: &Pe64Info,
    image_buf: &mut [u8],
) -> Result<(), LinuxLoadError> {
    if image_buf.is_empty() {
        return Err(LinuxLoadError::EmptyImage);
    }
    let hdr_len = (info.size_of_headers as usize)
        .min(raw.len())
        .min(image_buf.len());
    image_buf[..hdr_len].copy_from_slice(&raw[..hdr_len]);

    for sec in &info.sections {
        let va = sec.virtual_addr as usize;
        let raw_ptr = sec.raw_offset as usize;
        let raw_sz = sec.raw_size as usize;
        let virt_sz = sec.virtual_size as usize;
        let span = virt_sz.max(raw_sz);
        // A section may not overlap the (read-only) headers, and must fit.
        if va.saturating_add(span) > image_buf.len() || (span > 0 && va < hdr_len) {
            return Err(LinuxLoadError::SectionOutOfBounds {
                name: sec.name.clone(),
            });
        }
        // As the Windows loader: only `VirtualSize` bytes of file data are
        // mapped. Bytes past it belong to what follows in memory and must not
        // overwrite the neighbouring section.
        let copy_len = if virt_sz == 0 {
            raw_sz
        } else {
            raw_sz.min(virt_sz)
        };
        if copy_len > 0 {
            let bytes = raw
                .get(raw_ptr..raw_ptr.saturating_add(copy_len))
                .filter(|b| b.len() == copy_len)
                .ok_or_else(|| LinuxLoadError::TruncatedSection {
                    name: sec.name.clone(),
                })?;
            image_buf[va..va + copy_len].copy_from_slice(bytes);
        }
    }
    Ok(())
}

/// What [`apply_dir64_relocations_checked`] did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RelocOutcome {
    /// `IMAGE_REL_BASED_DIR64` entries applied.
    pub applied: usize,
    /// DIR64 entries whose 8-byte target does not fit the image: skipped.
    pub skipped_oob: usize,
    /// Entries of a type other than ABSOLUTE (padding) and DIR64 (the only
    /// type a PE32+ image carries): left unapplied.
    pub unsupported: usize,
}

/// Apply `IMAGE_REL_BASED_DIR64` base relocations in-place inside `image_buf`
/// for a load base `actual_base`. Returns the number of relocations applied.
/// Malformed directories end the walk silently; use
/// [`apply_dir64_relocations_checked`] to have them reported.
pub fn apply_dir64_relocations(
    raw: &[u8],
    info: &Pe64Info,
    image_buf: &mut [u8],
    actual_base: u64,
) -> usize {
    apply_dir64_relocations_checked(raw, info, image_buf, actual_base).map_or(0, |o| o.applied)
}

/// As [`apply_dir64_relocations`], failing with the reason when the directory
/// is malformed (truncated block header, block size under 8 or odd, block past
/// the directory, directory outside the image) instead of leaving the image
/// half-relocated with a success count. Nothing is written for a block unless
/// the whole directory up to it was well-formed.
pub fn apply_dir64_relocations_checked(
    raw: &[u8],
    info: &Pe64Info,
    image_buf: &mut [u8],
    actual_base: u64,
) -> Result<RelocOutcome, &'static str> {
    let mut outcome = RelocOutcome::default();
    let delta = actual_base.wrapping_sub(info.image_base);
    if delta == 0 {
        return Ok(outcome);
    }
    let Some((reloc_rva, reloc_size)) = data_directory(raw, DIR_BASERELOC) else {
        return Ok(outcome);
    };
    let start = reloc_rva as usize;
    let end = start
        .checked_add(reloc_size as usize)
        .filter(|&e| e <= image_buf.len())
        .ok_or("relocation directory lies outside the image")?;
    // Validate the block structure first: a malformed tail must not leave the
    // image relocated up to an arbitrary point.
    let mut off = start;
    while off < end {
        if off + 8 > end {
            return Err("truncated relocation block header");
        }
        let block_size =
            u32::from_le_bytes(image_buf[off + 4..off + 8].try_into().unwrap()) as usize;
        if block_size < 8 || block_size % 2 != 0 {
            return Err("relocation block size is invalid");
        }
        off = off
            .checked_add(block_size)
            .filter(|&e| e <= end)
            .ok_or("relocation block extends past the directory")?;
    }

    let mut off = start;
    while off < end {
        let page_rva_u32 = u32::from_le_bytes(image_buf[off..off + 4].try_into().unwrap());
        let block_size =
            u32::from_le_bytes(image_buf[off + 4..off + 8].try_into().unwrap()) as usize;
        let block_end = off + block_size;
        for i in 0..(block_size - 8) / 2 {
            let entry_off = off + 8 + i * 2;
            let entry = u16::from_le_bytes(image_buf[entry_off..entry_off + 2].try_into().unwrap());
            let kind = entry >> 12;
            let page_off = u32::from(entry & 0x0fff);
            if kind == 0 {
                continue;
            }
            if kind != REL_BASED_DIR64 {
                outcome.unsupported += 1;
                continue;
            }
            // 4 GiB RVA overflow guard: check in u32 space before widening to usize.
            match page_rva_u32.checked_add(page_off) {
                Some(target_rva)
                    if target_rva
                        .checked_add(8)
                        .is_some_and(|e| e <= info.size_of_image)
                        && (target_rva as usize)
                            .checked_add(8)
                            .is_some_and(|e| e <= image_buf.len()) =>
                {
                    let target = target_rva as usize;
                    let val = u64::from_le_bytes(image_buf[target..target + 8].try_into().unwrap());
                    image_buf[target..target + 8]
                        .copy_from_slice(&val.wrapping_add(delta).to_le_bytes());
                    outcome.applied += 1;
                }
                _ => outcome.skipped_oob += 1,
            }
        }
        off = block_end;
    }
    Ok(outcome)
}

/// Whether execution can continue without an import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportRequirement {
    /// An ordinary import: the image's code calls through its IAT slot
    /// unconditionally once it runs.
    Required,
    /// A delay-load import: resolved by the image's delay helper at first
    /// call, so a missing one fails only if that call happens.
    Optional,
}

/// What an import slot was bound to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportBinding {
    /// A Strata HLE implementation.
    Hle,
    /// The shared logged stub (returns `E_NOTIMPL`, does not perform the call).
    Stub,
    /// Left as the image built it (delay-load slots keep their helper thunks).
    Untouched,
}

/// One import of the image, with its identity kept for diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinuxImport {
    pub dll: String,
    /// The symbol name, `ordinal#N`, or an `<invalid ...>` placeholder.
    pub symbol: String,
    pub iat_rva: u32,
    pub requirement: ImportRequirement,
    pub binding: ImportBinding,
}

/// Summary of IAT binding performed by the Linux PE32+ loader.
#[derive(Debug, Default, Clone)]
pub struct LinuxBindReport {
    pub resolved_hle: usize,
    pub stubbed: usize,
    /// `dll!symbol` of every required import bound to the stub.
    pub unresolved: Vec<String>,
    /// Every import seen, in table order.
    pub imports: Vec<LinuxImport>,
    /// Structural errors that prevented a complete inspection of required imports.
    pub malformed: Vec<String>,
}

impl LinuxBindReport {
    /// Required imports without an implementation: running the image would
    /// reach the stub in place of each of these.
    pub fn required_unresolved(&self) -> impl Iterator<Item = &LinuxImport> {
        self.imports.iter().filter(|i| {
            i.requirement == ImportRequirement::Required && i.binding == ImportBinding::Stub
        })
    }

    /// Delay-load imports Strata has no implementation for.
    pub fn optional_unresolved(&self) -> impl Iterator<Item = &LinuxImport> {
        self.imports.iter().filter(|i| {
            i.requirement == ImportRequirement::Optional && resolve_hle(&i.dll, &i.symbol).is_none()
        })
    }

    /// Fails with every unresolved required import named.
    pub fn ensure_required_resolved(&self) -> Result<(), LinuxLoadError> {
        let mut missing: Vec<String> = self
            .required_unresolved()
            .map(|i| format!("{}!{}", i.dll, i.symbol))
            .collect();
        missing.extend(self.malformed.iter().cloned());
        if missing.is_empty() {
            Ok(())
        } else {
            Err(LinuxLoadError::UnresolvedRequiredImports(missing))
        }
    }
}

fn read_cstr(buf: &[u8], off: usize) -> Option<String> {
    if off >= buf.len() {
        return None;
    }
    let tail = &buf[off..];
    let len = tail.iter().position(|&b| b == 0)?;
    Some(String::from_utf8_lossy(&tail[..len]).into_owned())
}

/// Bind the mapped image's PE32+ Import Address Table against Strata's HLE
/// thunks (and logged unimplemented stubs for unknown imports).
pub fn bind_iat_in_buffer(raw: &[u8], info: &Pe64Info, image_buf: &mut [u8]) -> LinuxBindReport {
    let mut report = LinuxBindReport::default();
    let Some((imp_rva, imp_size)) = data_directory(raw, DIR_IMPORT) else {
        // Delay imports are an independent directory and can exist even when
        // the ordinary import directory is absent.
        record_delay_imports(raw, &mut report);
        return report;
    };
    let mut desc_off = imp_rva as usize;
    let directory_end = desc_off.checked_add(imp_size as usize);
    let Some(directory_end) = directory_end.filter(|end| *end <= image_buf.len()) else {
        report
            .malformed
            .push("<import directory outside image>".into());
        record_delay_imports(raw, &mut report);
        return report;
    };
    let mut terminated = false;
    while desc_off
        .checked_add(20)
        .is_some_and(|end| end <= directory_end)
    {
        let orig_first_thunk = u32_at(image_buf, desc_off) as usize;
        let name_rva = u32_at(image_buf, desc_off + 12) as usize;
        let first_thunk = u32_at(image_buf, desc_off + 16) as usize;
        if image_buf[desc_off..desc_off + 20]
            .iter()
            .all(|byte| *byte == 0)
        {
            terminated = true;
            break;
        }
        let dll_name = read_cstr(image_buf, name_rva)
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| format!("<invalid DLL name at RVA 0x{name_rva:x}>"));
        let lookup_base = if orig_first_thunk != 0 {
            orig_first_thunk
        } else {
            first_thunk
        };
        if first_thunk == 0 {
            report.malformed.push(format!("{dll_name}!<missing IAT>"));
            desc_off += 20;
            continue;
        }
        let mut idx = 0usize;
        loop {
            let Some(offset) = idx.checked_mul(8) else {
                report
                    .malformed
                    .push(format!("{dll_name}!<import table overflow>"));
                break;
            };
            let (Some(l_off), Some(iat_off)) = (
                lookup_base.checked_add(offset),
                first_thunk.checked_add(offset),
            ) else {
                report
                    .malformed
                    .push(format!("{dll_name}!<import table overflow>"));
                break;
            };
            if l_off.checked_add(8).is_none_or(|end| end > image_buf.len())
                || iat_off
                    .checked_add(8)
                    .is_none_or(|end| end > image_buf.len())
            {
                report
                    .malformed
                    .push(format!("{dll_name}!<truncated import table>"));
                break;
            }
            let entry = u64_at(image_buf, l_off);
            if entry == 0 {
                break;
            }
            // `ordinal#N`, as the PE parser and `resolve_hle` name ordinals.
            let func_name = if (entry & (1u64 << 63)) != 0 {
                format!("ordinal#{}", entry & 0xffff)
            } else {
                // A PE32+ import-by-name value is a 31-bit RVA. Do not mask
                // malformed high bits into a different, valid symbol name.
                let hint_name_rva = entry as usize;
                (entry <= 0x7fff_ffff)
                    .then(|| {
                        hint_name_rva
                            .checked_add(2)
                            .and_then(|off| read_cstr(image_buf, off))
                    })
                    .flatten()
                    .filter(|name| !name.is_empty())
                    .unwrap_or_else(|| format!("<invalid import name at RVA 0x{hint_name_rva:x}>"))
            };
            // An IAT slot inside the PE headers (or past the image) would
            // corrupt them: fail closed and name it, as the Windows binder does.
            if info
                .validate_write_target(crate::pe::HeaderWriteTarget::IatSlot, iat_off as u64, 8)
                .is_err()
            {
                report.malformed.push(format!(
                    "{dll_name}!{func_name}<IAT slot at RVA 0x{iat_off:x} inside PE headers>"
                ));
                idx += 1;
                continue;
            }
            let (addr, binding) = if let Some(hle) = resolve_hle(&dll_name, &func_name) {
                report.resolved_hle += 1;
                (hle as u64, ImportBinding::Hle)
            } else {
                report.stubbed += 1;
                report.unresolved.push(format!("{dll_name}!{func_name}"));
                (
                    logged_unimplemented_stub as *const () as usize as u64,
                    ImportBinding::Stub,
                )
            };
            report.imports.push(LinuxImport {
                dll: dll_name.clone(),
                symbol: func_name,
                iat_rva: iat_off as u32,
                requirement: ImportRequirement::Required,
                binding,
            });
            image_buf[iat_off..iat_off + 8].copy_from_slice(&addr.to_le_bytes());
            idx += 1;
        }
        desc_off += 20;
    }
    if !terminated {
        report
            .malformed
            .push("<unterminated import directory>".into());
    }
    record_delay_imports(raw, &mut report);
    report
}

/// Records the image's delay-load imports as optional. Their IAT slots are
/// left alone: the image's own delay helper resolves them at first call.
fn record_delay_imports(raw: &[u8], report: &mut LinuxBindReport) {
    let Ok(info) = parse_pe64(raw) else {
        return;
    };
    for dll in info
        .imports
        .iter()
        .filter(|d| d.delay_module_handle_rva.is_some())
    {
        for (i, symbol) in dll.functions.iter().enumerate() {
            report.imports.push(LinuxImport {
                dll: dll.dll_name.clone(),
                symbol: symbol.clone(),
                iat_rva: dll.first_thunk_rva.saturating_add((i * 8) as u32),
                requirement: ImportRequirement::Optional,
                binding: ImportBinding::Untouched,
            });
        }
    }
}

/// Rejects running an image away from its preferred base when it carries no
/// base relocations: its absolute addresses would all be wrong.
pub fn check_relocatable(
    info: &Pe64Info,
    raw: &[u8],
    actual_base: u64,
) -> Result<(), LinuxLoadError> {
    if actual_base != info.image_base && data_directory(raw, DIR_BASERELOC).is_none() {
        return Err(LinuxLoadError::NotRelocatable {
            preferred: info.image_base,
            actual: actual_base,
        });
    }
    Ok(())
}

/// Convert PE section characteristics (`IMAGE_SCN_MEM_*`) to POSIX `PROT_*` flags.
pub const fn section_prot_flags(characteristics: u32) -> i32 {
    const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
    const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    let mut p = 0;
    if (characteristics & IMAGE_SCN_MEM_READ) != 0 {
        p |= PROT_READ;
    }
    if (characteristics & IMAGE_SCN_MEM_WRITE) != 0 {
        p |= PROT_WRITE;
    }
    if (characteristics & IMAGE_SCN_MEM_EXECUTE) != 0 {
        p |= PROT_EXEC;
    }
    if p == 0 { PROT_READ } else { p }
}

/// A PE32+ image mapped directly into Linux virtual memory via `mmap`.
#[cfg(target_os = "linux")]
pub struct LinuxMappedImage {
    pub base: *mut u8,
    pub size: usize,
    pub entry_point: usize,
    pub relocations_applied: usize,
    pub bind_report: LinuxBindReport,
    pub path: PathBuf,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut std::ffi::c_void;
    fn mprotect(addr: *mut std::ffi::c_void, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
}

#[cfg(target_os = "linux")]
impl LinuxMappedImage {
    /// Map a PE32+ executable/DLL into Linux virtual memory, relocate it,
    /// bind its IAT to Strata HLE thunks, and apply per-section page protections.
    /// Unresolved required imports are bound to the shared stub and listed in
    /// the report; see [`Self::load_checked`] to reject them instead.
    pub fn load(raw: &[u8], path: PathBuf) -> Result<Self, LinuxLoadError> {
        Self::load_inner(raw, path, false)
    }

    /// As [`Self::load`], failing with
    /// [`LinuxLoadError::UnresolvedRequiredImports`] (naming each `dll!symbol`)
    /// when an ordinary import has no implementation.
    pub fn load_checked(raw: &[u8], path: PathBuf) -> Result<Self, LinuxLoadError> {
        Self::load_inner(raw, path, true)
    }

    fn load_inner(
        raw: &[u8],
        path: PathBuf,
        require_imports: bool,
    ) -> Result<Self, LinuxLoadError> {
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const MAP_PRIVATE: i32 = 0x02;
        const MAP_ANONYMOUS: i32 = 0x20;
        let info = parse_pe64(raw)?;
        crate::pe::validate_entry_rva(&info)?;
        let size = (info.size_of_image as usize).next_multiple_of(4096);
        if size == 0 {
            return Err(LinuxLoadError::EmptyImage);
        }
        let ptr = unsafe {
            mmap(
                info.image_base as *mut std::ffi::c_void,
                size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr.is_null() || (ptr as isize) == -1 {
            return Err(LinuxLoadError::MmapFailed(
                std::io::Error::last_os_error().raw_os_error().unwrap_or(-1),
            ));
        }
        let buf = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, size) };
        if let Err(e) = check_relocatable(&info, raw, ptr as u64)
            .and_then(|()| map_sections_into(raw, &info, buf))
        {
            unsafe { munmap(ptr, size) };
            return Err(e);
        }
        let relocations_applied = match apply_dir64_relocations_checked(raw, &info, buf, ptr as u64)
        {
            Ok(outcome) => outcome.applied,
            Err(reason) => {
                unsafe { munmap(ptr, size) };
                return Err(LinuxLoadError::BadRelocations(reason));
            }
        };
        let bind_report = bind_iat_in_buffer(raw, &info, buf);
        if require_imports && let Err(e) = bind_report.ensure_required_resolved() {
            unsafe { munmap(ptr, size) };
            return Err(e);
        }
        // Headers are read-only once mapped, as the Windows loader leaves them.
        let header_len = (info.size_of_headers as usize)
            .next_multiple_of(4096)
            .min(size);
        if header_len > 0 && unsafe { mprotect(ptr, header_len, PROT_READ) } != 0 {
            unsafe { munmap(ptr, size) };
            return Err(LinuxLoadError::MprotectFailed(
                std::io::Error::last_os_error().raw_os_error().unwrap_or(-1),
            ));
        }

        for sec in &info.sections {
            let page_start = (sec.virtual_addr as usize) & !4095;
            let page_len = sec.virtual_size.max(sec.raw_size).max(1) as usize;
            let aligned_len = (page_len + (sec.virtual_addr as usize - page_start))
                .next_multiple_of(4096)
                .min(size.saturating_sub(page_start));
            if aligned_len > 0 {
                let prot = section_prot_flags(sec.characteristics);
                let rc = unsafe {
                    mprotect(
                        (ptr as *mut u8).add(page_start) as *mut _,
                        aligned_len,
                        prot,
                    )
                };
                if rc != 0 {
                    unsafe { munmap(ptr, size) };
                    return Err(LinuxLoadError::MprotectFailed(
                        std::io::Error::last_os_error().raw_os_error().unwrap_or(-1),
                    ));
                }
            }
        }

        let entry_point = if info.entry_rva == 0 {
            0
        } else {
            (ptr as usize).wrapping_add(info.entry_rva as usize)
        };
        Ok(Self {
            base: ptr as *mut u8,
            size,
            entry_point,
            relocations_applied,
            bind_report,
            path,
        })
    }
}

#[cfg(target_os = "linux")]
impl Drop for LinuxMappedImage {
    fn drop(&mut self) {
        if !self.base.is_null() && self.size > 0 {
            unsafe {
                munmap(self.base as *mut std::ffi::c_void, self.size);
            }
        }
    }
}

/// Parse, map into a buffer, relocate, and bind a PE32+ image (platform-independent
/// verification entry point used by unit tests on all OSes).
pub fn dry_run_linux_load(
    raw: &[u8],
    load_base: u64,
) -> Result<(usize, LinuxBindReport), LinuxLoadError> {
    let info = parse_pe64(raw)?;
    crate::pe::validate_entry_rva(&info)?;
    let size = (info.size_of_image as usize).next_multiple_of(4096);
    if size == 0 {
        return Err(LinuxLoadError::EmptyImage);
    }
    let mut buf = vec![0u8; size];
    check_relocatable(&info, raw, load_base)?;
    map_sections_into(raw, &info, &mut buf)?;
    let relocs = apply_dir64_relocations_checked(raw, &info, &mut buf, load_base)
        .map_err(LinuxLoadError::BadRelocations)?
        .applied;
    let report = bind_iat_in_buffer(raw, &info, &mut buf);
    Ok((relocs, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_prot_flags_map_rwx_correctly() {
        assert_eq!(section_prot_flags(0x6000_0020), 1 | 4); // RX
        assert_eq!(section_prot_flags(0xC000_0040), 1 | 2); // RW
        assert_eq!(section_prot_flags(0x4000_0040), 1); // R
        assert_eq!(section_prot_flags(0), 1); // default R
    }

    #[test]
    fn linux_pe_mapper_maps_relocates_and_binds_synthetic_pe() {
        let pe = crate::testpe::TestPe {
            text: vec![0xC3],
            data: crate::testpe::BASE.to_le_bytes().to_vec(),
            relocs: vec![crate::testpe::DATA],
            ..Default::default()
        };
        let raw = pe.build();
        let (relocs, report) = dry_run_linux_load(&raw, 0x0000_7000_0000_0000).unwrap();
        assert_eq!(relocs, 1);
        assert_eq!(report.stubbed, 0);
    }

    #[test]
    fn unresolved_import_report_preserves_dll_name_and_ordinal() {
        let mut raw = crate::testpe::TestPe::default().build();
        let mut info = parse_pe64(&raw).unwrap();
        // The hand-built `image` below places its IAT at low offsets.
        info.size_of_headers = 0x100;
        let pe_off = u32_at(&raw, 0x3c) as usize;
        let dir = pe_off + 24 + OPT_DIRS + DIR_IMPORT * 8;
        raw[dir..dir + 4].copy_from_slice(&0x100u32.to_le_bytes());
        raw[dir + 4..dir + 8].copy_from_slice(&40u32.to_le_bytes());

        let mut image = vec![0u8; 0x400];
        image[0x100..0x104].copy_from_slice(&0x200u32.to_le_bytes());
        image[0x10c..0x110].copy_from_slice(&0x180u32.to_le_bytes());
        image[0x110..0x114].copy_from_slice(&0x240u32.to_le_bytes());
        image[0x180..0x18c].copy_from_slice(b"unknown.dll\0");
        image[0x200..0x208].copy_from_slice(&0x280u64.to_le_bytes());
        image[0x208..0x210].copy_from_slice(&((1u64 << 63) | 42).to_le_bytes());
        image[0x282..0x28a].copy_from_slice(b"Missing\0");

        let report = bind_iat_in_buffer(&raw, &info, &mut image);
        assert_eq!(report.resolved_hle, 0);
        assert_eq!(report.stubbed, 2);
        assert_eq!(
            report.unresolved,
            ["unknown.dll!Missing", "unknown.dll!ordinal#42"]
        );
        let required: Vec<_> = report
            .required_unresolved()
            .map(|i| (i.symbol.as_str(), i.iat_rva))
            .collect();
        assert_eq!(required, [("Missing", 0x240), ("ordinal#42", 0x248)]);
        match report.ensure_required_resolved() {
            Err(LinuxLoadError::UnresolvedRequiredImports(names)) => {
                assert_eq!(names, ["unknown.dll!Missing", "unknown.dll!ordinal#42"]);
            }
            other => panic!("expected unresolved imports, got {other:?}"),
        }
        let stub = logged_unimplemented_stub as *const () as usize as u64;
        assert_eq!(u64_at(&image, 0x240), stub);
        assert_eq!(u64_at(&image, 0x248), stub);

        // High bits on a name RVA must not be truncated into the valid
        // "Missing" name at 0x280.
        image[0x200..0x208].copy_from_slice(&0x1_0000_0280u64.to_le_bytes());
        let malformed_rva = bind_iat_in_buffer(&raw, &info, &mut image);
        assert_eq!(
            malformed_rva.imports[0].symbol,
            "<invalid import name at RVA 0x100000280>"
        );

        image[0x10c..0x110].copy_from_slice(&0x900u32.to_le_bytes());
        image[0x200..0x208].copy_from_slice(&0x800u64.to_le_bytes());
        let malformed = bind_iat_in_buffer(&raw, &info, &mut image);
        assert_eq!(malformed.stubbed, 2);
        assert_eq!(
            malformed.unresolved,
            [
                "<invalid DLL name at RVA 0x900>!<invalid import name at RVA 0x800>",
                "<invalid DLL name at RVA 0x900>!ordinal#42"
            ]
        );
    }

    #[test]
    fn malformed_required_import_tables_fail_closed() {
        let mut raw = crate::testpe::TestPe::default().build();
        let mut info = parse_pe64(&raw).unwrap();
        // The hand-built `image` below places its IAT at low offsets.
        info.size_of_headers = 0x100;
        let pe_off = u32_at(&raw, 0x3c) as usize;
        let dir = pe_off + 24 + OPT_DIRS + DIR_IMPORT * 8;
        raw[dir..dir + 4].copy_from_slice(&0x100u32.to_le_bytes());
        raw[dir + 4..dir + 8].copy_from_slice(&40u32.to_le_bytes());
        let mut image = vec![0u8; 0x400];
        image[0x100..0x104].copy_from_slice(&0x3fcu32.to_le_bytes());
        image[0x10c..0x110].copy_from_slice(&0x180u32.to_le_bytes());
        image[0x110..0x114].copy_from_slice(&0x240u32.to_le_bytes());
        image[0x180..0x18c].copy_from_slice(b"unknown.dll\0");
        let report = bind_iat_in_buffer(&raw, &info, &mut image);
        assert_eq!(report.malformed, ["unknown.dll!<truncated import table>"]);
        assert!(report.ensure_required_resolved().is_err());

        // The descriptor itself fits, but there is no terminating descriptor
        // inside the directory declared by the image.
        raw[dir + 4..dir + 8].copy_from_slice(&20u32.to_le_bytes());
        let report = bind_iat_in_buffer(&raw, &info, &mut image);
        assert!(
            report
                .malformed
                .iter()
                .any(|s| s == "<unterminated import directory>")
        );
        assert!(report.ensure_required_resolved().is_err());

        raw[dir + 4..dir + 8].copy_from_slice(&0x1000u32.to_le_bytes());
        let report = bind_iat_in_buffer(&raw, &info, &mut image);
        assert_eq!(report.malformed, ["<import directory outside image>"]);
        assert!(report.ensure_required_resolved().is_err());
    }

    #[test]
    fn images_without_relocations_only_load_at_their_preferred_base() {
        let raw = crate::testpe::TestPe {
            text: vec![0xC3],
            ..Default::default()
        }
        .build();
        assert!(dry_run_linux_load(&raw, crate::testpe::BASE).is_ok());
        assert!(matches!(
            dry_run_linux_load(&raw, 0x0000_7000_0000_0000),
            Err(LinuxLoadError::NotRelocatable { .. })
        ));
    }

    #[test]
    fn hle_and_delay_load_imports_are_classified() {
        use crate::testpe::{RDATA, TestPe, at};
        let mut pe = TestPe::default();
        // Ordinary import of xmem.dll!XMemIsToolsMemAvailable (an HLE export).
        let desc = [RDATA + 0x40, 0, 0, RDATA + 0x80, RDATA + 0x60]
            .map(u32::to_le_bytes)
            .concat();
        at(&mut pe.rdata, 0, &desc);
        for table in [0x40, 0x60] {
            at(
                &mut pe.rdata,
                table,
                &[u64::from(RDATA + 0x90), 0].map(u64::to_le_bytes).concat(),
            );
        }
        at(&mut pe.rdata, 0x80, b"xmem.dll\0");
        at(&mut pe.rdata, 0x92, b"XMemIsToolsMemAvailable\0");
        // Delay-load descriptor (version 1) for strata_missing.dll!Later.
        let delay = [
            1,
            RDATA + 0x140,
            RDATA + 0x150,
            RDATA + 0x160,
            RDATA + 0x170,
            0,
            0,
            0,
        ]
        .map(u32::to_le_bytes)
        .concat();
        at(&mut pe.rdata, 0x100, &delay);
        at(&mut pe.rdata, 0x140, b"strata_missing.dll\0");
        at(
            &mut pe.rdata,
            0x170,
            &[u64::from(RDATA + 0x180), 0].map(u64::to_le_bytes).concat(),
        );
        at(&mut pe.rdata, 0x182, b"Later\0");
        pe.dirs = vec![(1, RDATA, 40), (13, RDATA + 0x100, 64)];
        let raw = pe.build();
        let (_, report) = dry_run_linux_load(&raw, crate::testpe::BASE).unwrap();
        assert_eq!(report.resolved_hle, 1);
        assert!(report.ensure_required_resolved().is_ok());
        let optional: Vec<_> = report
            .optional_unresolved()
            .map(|i| format!("{}!{}", i.dll, i.symbol))
            .collect();
        assert_eq!(optional, ["strata_missing.dll!Later"]);
        assert!(
            report
                .imports
                .iter()
                .any(|i| i.binding == ImportBinding::Untouched)
        );
    }

    #[test]
    fn delay_imports_are_reported_without_an_ordinary_import_directory() {
        use crate::testpe::{RDATA, TestPe, at};
        let mut pe = TestPe::default();
        let delay = [1, RDATA + 0x40, 0, RDATA + 0x60, RDATA + 0x70, 0, 0, 0]
            .map(u32::to_le_bytes)
            .concat();
        at(&mut pe.rdata, 0, &delay);
        at(&mut pe.rdata, 0x40, b"missing.dll\0");
        at(
            &mut pe.rdata,
            0x70,
            &[u64::from(RDATA + 0x90), 0].map(u64::to_le_bytes).concat(),
        );
        at(&mut pe.rdata, 0x92, b"Later\0");
        pe.dirs = vec![(13, RDATA, 64)];
        let raw = pe.build();
        let (_, report) = dry_run_linux_load(&raw, crate::testpe::BASE).unwrap();
        assert_eq!(
            report
                .optional_unresolved()
                .map(|i| i.symbol.as_str())
                .collect::<Vec<_>>(),
            ["Later"]
        );
        assert_eq!(report.imports[0].dll, "missing.dll");
        assert_eq!(report.imports[0].binding, ImportBinding::Untouched);
    }

    #[test]
    fn linux_pe_mapper_rejects_truncated_section_data() {
        let mut raw = crate::testpe::TestPe {
            text: vec![0xc3],
            ..Default::default()
        }
        .build();
        let info = parse_pe64(&raw).unwrap();
        let section = info.sections.iter().find(|s| s.raw_size > 1).unwrap();
        raw.truncate((section.raw_offset + section.raw_size - 1) as usize);
        assert!(matches!(
            parse_pe64(&raw),
            Err(PeError::BadSectionRange { .. })
        ));
        let mut buffer = vec![0; info.size_of_image as usize];
        assert!(matches!(
            map_sections_into(&raw, &info, &mut buffer),
            Err(LinuxLoadError::TruncatedSection { .. })
        ));
    }

    /// File offset of field `field` of section header `index` of a testpe image.
    fn section_field(index: usize, field: usize) -> usize {
        0x40 + 24 + 240 + index * 40 + field
    }

    #[test]
    fn malformed_relocation_directories_fail_instead_of_half_relocating() {
        use crate::testpe::{BASE, DATA, HEADERS, RAW, TestPe};
        let pe = TestPe {
            text: vec![0xC3],
            data: BASE.to_le_bytes().to_vec(),
            relocs: vec![DATA],
            ..Default::default()
        };
        let good = pe.build();
        let load = 0x0000_7000_0000_0000u64;
        assert_eq!(dry_run_linux_load(&good, load).unwrap().0, 1);

        let block = HEADERS + RAW * 3; // .reloc file offset
        for (size, why) in [(7u32, "invalid"), (0x1000, "past the directory")] {
            let mut raw = good.clone();
            raw[block + 4..block + 8].copy_from_slice(&size.to_le_bytes());
            match dry_run_linux_load(&raw, load) {
                Err(LinuxLoadError::BadRelocations(reason)) => {
                    assert!(reason.contains(why), "{reason}");
                }
                other => panic!("expected BadRelocations({why}), got {other:?}"),
            }
        }
        // The tolerant entry point reports 0 and leaves the image untouched.
        let info = parse_pe64(&good).unwrap();
        let mut raw = good.clone();
        raw[block + 4..block + 8].copy_from_slice(&7u32.to_le_bytes());
        let mut buf = vec![0u8; info.size_of_image as usize];
        map_sections_into(&raw, &info, &mut buf).unwrap();
        let before = buf.clone();
        assert_eq!(apply_dir64_relocations(&raw, &info, &mut buf, load), 0);
        assert_eq!(buf, before);
    }

    #[test]
    fn load_rejects_entry_outside_image_before_mapping() {
        let mut raw = crate::testpe::TestPe::default().build();
        let pe_off = u32_at(&raw, 0x3c) as usize;
        let entry_offset = pe_off + 24 + 16;
        let image_size = parse_pe64(&raw).unwrap().size_of_image;
        for entry in [image_size, u32::MAX] {
            raw[entry_offset..entry_offset + 4].copy_from_slice(&entry.to_le_bytes());
            assert!(matches!(
                dry_run_linux_load(&raw, 0),
                Err(LinuxLoadError::Pe(PeError::InvalidOptionalHeader))
            ));
            #[cfg(target_os = "linux")]
            assert!(matches!(
                LinuxMappedImage::load(&raw, PathBuf::new()),
                Err(LinuxLoadError::Pe(PeError::InvalidOptionalHeader))
            ));
        }
        raw[entry_offset..entry_offset + 4].copy_from_slice(&0u32.to_le_bytes());
        assert!(crate::pe::validate_entry_rva(&parse_pe64(&raw).unwrap()).is_ok());
    }

    #[test]
    fn relocation_targets_past_the_image_and_unknown_types_are_counted() {
        use crate::testpe::{BASE, DATA, HEADERS, RAW, TestPe};
        let pe = TestPe {
            text: vec![0xC3],
            data: BASE.to_le_bytes().to_vec(),
            relocs: vec![DATA],
            ..Default::default()
        };
        let mut raw = pe.build();
        let block = HEADERS + RAW * 3;
        // One block, page 0x4000: DIR64 at 0xFFC (spills past SizeOfImage
        // 0x5000), HIGHLOW (type 3), and the DIR64 target at DATA is replaced.
        let entries: [u16; 2] = [(10 << 12) | 0xFFC, (3 << 12) | 0x10];
        raw[block..block + 4].copy_from_slice(&0x4000u32.to_le_bytes());
        raw[block + 4..block + 8].copy_from_slice(&12u32.to_le_bytes());
        for (i, e) in entries.iter().enumerate() {
            raw[block + 8 + i * 2..block + 10 + i * 2].copy_from_slice(&e.to_le_bytes());
        }
        let info = parse_pe64(&raw).unwrap();
        let mut buf = vec![0u8; info.size_of_image as usize];
        map_sections_into(&raw, &info, &mut buf).unwrap();
        let out = apply_dir64_relocations_checked(&raw, &info, &mut buf, 0x7000_0000_0000).unwrap();
        assert_eq!(
            out,
            RelocOutcome {
                applied: 0,
                skipped_oob: 1,
                unsupported: 1
            }
        );
    }

    #[test]
    fn section_data_is_clamped_to_virtual_size_and_cannot_cover_headers() {
        use crate::testpe::{TEXT, TestPe};
        let mut raw = TestPe {
            text: vec![0xAA; 0x20],
            ..Default::default()
        }
        .build();
        let info = parse_pe64(&raw).unwrap();
        let mut buf = vec![0u8; info.size_of_image as usize];
        map_sections_into(&raw, &info, &mut buf).unwrap();
        assert_eq!(buf[TEXT as usize + 0x1f], 0xAA);

        // VirtualSize 4 < SizeOfRawData: the other file bytes are not mapped.
        raw[section_field(0, 8)..section_field(0, 12)].copy_from_slice(&4u32.to_le_bytes());
        let info = parse_pe64(&raw).unwrap();
        let mut buf = vec![0u8; info.size_of_image as usize];
        map_sections_into(&raw, &info, &mut buf).unwrap();
        assert_eq!(buf[TEXT as usize + 3], 0xAA);
        assert_eq!(
            buf[TEXT as usize + 4],
            0,
            "bytes past VirtualSize stay unmapped"
        );

        // A section starting inside the headers is refused, not copied over them.
        raw[section_field(0, 12)..section_field(0, 16)].copy_from_slice(&0x100u32.to_le_bytes());
        let info = parse_pe64(&raw).unwrap();
        let mut buf = vec![0u8; info.size_of_image as usize];
        assert!(matches!(
            map_sections_into(&raw, &info, &mut buf),
            Err(LinuxLoadError::SectionOutOfBounds { .. })
        ));
    }

    #[test]
    fn an_iat_inside_the_pe_headers_is_not_written() {
        let raw = crate::testpe::TestPe::default().build();
        let info = parse_pe64(&raw).unwrap();
        let mut raw = raw;
        let pe_off = u32_at(&raw, 0x3c) as usize;
        let dir = pe_off + 24 + OPT_DIRS + DIR_IMPORT * 8;
        raw[dir..dir + 4].copy_from_slice(&0x100u32.to_le_bytes());
        raw[dir + 4..dir + 8].copy_from_slice(&40u32.to_le_bytes());
        let mut image = vec![0u8; 0x400];
        image[0x10c..0x110].copy_from_slice(&0x180u32.to_le_bytes()); // name
        image[0x110..0x114].copy_from_slice(&0x40u32.to_le_bytes()); // FirstThunk in headers
        image[0x180..0x18c].copy_from_slice(b"unknown.dll ");
        image[0x200..0x208].copy_from_slice(&0x280u64.to_le_bytes());
        image[0x100..0x104].copy_from_slice(&0x200u32.to_le_bytes()); // OriginalFirstThunk
        image[0x282..0x28a].copy_from_slice(b"Missing ");
        let headers_before = image[0x40..0x48].to_vec();
        let report = bind_iat_in_buffer(&raw, &info, &mut image);
        assert_eq!(image[0x40..0x48], headers_before[..]);
        assert!(
            report
                .malformed
                .iter()
                .any(|m| m.contains("inside PE headers"))
        );
        assert!(report.ensure_required_resolved().is_err());
    }
}
