//! Clean-room PE32+ (x86-64) executable & import-table parser (zero external crates).

use thiserror::Error;

/// Kind of loader write target checked against [`Pe64Info::size_of_headers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderWriteTarget {
    /// Import Address Table (IAT) thunk slot.
    IatSlot,
    /// Delay-load `IMAGE_DELAYLOAD_DESCRIPTOR` module handle (`HMODULE`) slot.
    DelayLoadModuleHandle,
    /// TLS directory `AddressOfIndex` (`u32`) slot.
    TlsIndex,
}

#[derive(Debug, Error)]
pub enum PeError {
    #[error("file too small for PE32+ headers ({len} bytes)")]
    TooSmall { len: usize },
    #[error("missing MZ DOS signature")]
    BadDosMagic,
    #[error("missing PE\\0\\0 signature")]
    BadPeMagic,
    #[error("not a PE32+ (64-bit) image (magic=0x{magic:04x})")]
    NotPe64 { magic: u16 },
    #[error("invalid PE32+ optional header size or data directories")]
    InvalidOptionalHeader,
    #[error("PE section table is truncated")]
    TruncatedSectionTable,
    #[error("PE section {name} extends outside the image or file")]
    BadSectionRange { name: String },
    #[error("import table is implausibly large (more than {limit} thunks)")]
    ImportTableTooLarge { limit: usize },
    #[error("refusing {target:?} write at RVA 0x{rva:x} (len {len}) inside PE headers (size_of_headers=0x{size_of_headers:x})")]
    WriteInsidePeHeaders {
        target: HeaderWriteTarget,
        rva: u64,
        len: u64,
        size_of_headers: u32,
    },
}

#[derive(Debug, Clone)]
pub struct Section {
    pub name: String,
    pub virtual_addr: u32,
    pub virtual_size: u32,
    pub raw_offset: u32,
    pub raw_size: u32,
    pub characteristics: u32,
}

#[derive(Debug, Clone)]
pub struct ImportDll {
    pub dll_name: String,
    pub first_thunk_rva: u32,
    pub functions: Vec<String>,
    /// Delay-load import (`IMAGE_DELAYLOAD_DESCRIPTOR`): RVA of the slot the
    /// delay helper keeps the module handle in. `None` for ordinary imports.
    pub delay_module_handle_rva: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportFunc {
    /// Export name, or empty string for ordinal-only exports.
    pub name: String,
    pub ordinal: u32,
    /// Code/data RVA within the image, or `0` when `forwarder` is `Some(...)`.
    pub rva: u32,
    /// Forwarder string (e.g. `"KERNEL32.GetTickCount"` or `"OTHER.#12"`) when
    /// the export RVA falls inside the export directory.
    pub forwarder: Option<String>,
}

/// Parses a PE export forwarder string (`"TARGET.Export"` or `"TARGET.#42"`)
/// into `(dll_name_with_ext, target_symbol_or_ordinal)`.
pub fn parse_forwarder(fwd: &str) -> Option<(String, String)> {
    let (raw_dll, raw_sym) = fwd.rsplit_once('.')?;
    let raw_dll = raw_dll.trim();
    let raw_sym = raw_sym.trim();
    if raw_dll.is_empty() || raw_sym.is_empty() {
        return None;
    }
    let dll = if raw_dll.to_ascii_lowercase().ends_with(".dll") {
        raw_dll.to_ascii_lowercase()
    } else {
        format!("{}.dll", raw_dll.to_ascii_lowercase())
    };
    let sym = if let Some(ord) = raw_sym.strip_prefix('#') {
        let parsed: u16 = ord.parse().ok()?;
        format!("ordinal#{parsed}")
    } else {
        raw_sym.to_string()
    };
    Some((dll, sym))
}

#[derive(Debug, Clone)]
pub struct Pe64Info {
    /// `IMAGE_FILE_DLL` is set: the entry point is `DllMain`.
    pub is_dll: bool,
    pub image_base: u64,
    pub entry_rva: u32,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    /// `SizeOfStackReserve`: the stack the entry thread asks for.
    pub stack_reserve: u64,
    pub reloc_dir_rva: u32,
    pub reloc_dir_size: u32,
    pub tls_dir_rva: u32,
    pub tls_dir_size: u32,
    /// `IMAGE_DIRECTORY_ENTRY_EXCEPTION` (`.pdata`, an array of `RUNTIME_FUNCTION`).
    pub exception_dir_rva: u32,
    pub exception_dir_size: u32,
    pub sections: Vec<Section>,
    pub imports: Vec<ImportDll>,
    pub exports: Vec<ExportFunc>,
}

impl Pe64Info {
    pub fn total_import_count(&self) -> usize {
        self.imports.iter().map(|d| d.functions.len()).sum()
    }

    /// Finds an export entry by `name` or `ordinal#N`.
    pub fn export_entry(&self, func: &str) -> Option<&ExportFunc> {
        if let Some(ord) = func.strip_prefix("ordinal#") {
            let ord: u16 = ord.parse().ok()?;
            return self.exports.iter().find(|e| e.ordinal == u32::from(ord));
        }
        self.exports
            .iter()
            .find(|e| !e.name.is_empty() && e.name == func)
    }

    /// RVA of an export named `func`, or `ordinal#N`. Returns `None` for forwarded exports.
    pub fn export_rva(&self, func: &str) -> Option<u32> {
        let entry = self.export_entry(func)?;
        if entry.forwarder.is_some() || entry.rva == 0 {
            return None;
        }
        Some(entry.rva)
    }

    /// Guards loader writes (IAT slots, delay-load `HMODULE` slots, and TLS index
    /// writes) against corrupting the mapped PE headers (`0..size_of_headers`) or
    /// overflowing past `size_of_image`.
    pub fn validate_write_target(
        &self,
        target: HeaderWriteTarget,
        rva: u64,
        len: u64,
    ) -> Result<(), PeError> {
        let headers = u64::from(self.size_of_headers);
        let image_end = u64::from(self.size_of_image);
        let end = match rva.checked_add(len) {
            Some(e) if len > 0 => e,
            _ => {
                return Err(PeError::WriteInsidePeHeaders {
                    target,
                    rva,
                    len,
                    size_of_headers: self.size_of_headers,
                });
            }
        };
        if rva < headers || end > image_end {
            return Err(PeError::WriteInsidePeHeaders {
                target,
                rva,
                len,
                size_of_headers: self.size_of_headers,
            });
        }
        Ok(())
    }
}

pub fn parse_pe64(bytes: &[u8]) -> Result<Pe64Info, PeError> {
    if bytes.len() < 0x100 {
        return Err(PeError::TooSmall { len: bytes.len() });
    }
    if &bytes[0..2] != b"MZ" {
        return Err(PeError::BadDosMagic);
    }

    let pe_off = u32_at(bytes, 0x3c) as usize;
    if pe_off + 24 + 0x70 > bytes.len() {
        return Err(PeError::TooSmall { len: bytes.len() });
    }
    if &bytes[pe_off..pe_off + 4] != b"PE\0\0" {
        return Err(PeError::BadPeMagic);
    }

    let num_sections = u16_at(bytes, pe_off + 6) as usize;
    let is_dll = u16_at(bytes, pe_off + 22) & 0x2000 != 0;
    let opt_size = u16_at(bytes, pe_off + 20) as usize;
    let opt_off = pe_off + 24;
    let magic = u16_at(bytes, opt_off);
    if magic != 0x20b {
        return Err(PeError::NotPe64 { magic });
    }
    if opt_size < 112 || opt_off + opt_size > bytes.len() {
        return Err(PeError::InvalidOptionalHeader);
    }

    let entry_rva = u32_at(bytes, opt_off + 16);
    let image_base = u64_at(bytes, opt_off + 24);
    let size_of_image = u32_at(bytes, opt_off + 56);
    let size_of_headers = u32_at(bytes, opt_off + 60);
    let stack_reserve = u64_at(bytes, opt_off + 72);
    let num_rva_and_sizes = u32_at(bytes, opt_off + 108) as usize;
    if num_rva_and_sizes > (opt_size - 112) / 8 {
        return Err(PeError::InvalidOptionalHeader);
    }

    let (export_dir_rva, export_dir_size) = if num_rva_and_sizes >= 1 {
        (
            u32_at(bytes, opt_off + 112),
            u32_at(bytes, opt_off + 112 + 4),
        )
    } else {
        (0, 0)
    };
    let import_dir_rva = if num_rva_and_sizes >= 2 {
        u32_at(bytes, opt_off + 112 + 8)
    } else {
        0
    };
    let (reloc_dir_rva, reloc_dir_size) = if num_rva_and_sizes >= 6 {
        (
            u32_at(bytes, opt_off + 112 + 5 * 8),
            u32_at(bytes, opt_off + 112 + 5 * 8 + 4),
        )
    } else {
        (0, 0)
    };
    let (exception_dir_rva, exception_dir_size) = if num_rva_and_sizes >= 4 {
        (
            u32_at(bytes, opt_off + 112 + 3 * 8),
            u32_at(bytes, opt_off + 112 + 3 * 8 + 4),
        )
    } else {
        (0, 0)
    };
    let (tls_dir_rva, tls_dir_size) = if num_rva_and_sizes >= 10 {
        (
            u32_at(bytes, opt_off + 112 + 9 * 8),
            u32_at(bytes, opt_off + 112 + 9 * 8 + 4),
        )
    } else {
        (0, 0)
    };

    let delay_dir_rva = if num_rva_and_sizes >= 14 {
        u32_at(bytes, opt_off + 112 + 13 * 8)
    } else {
        0
    };

    let sec_table_off = opt_off + opt_size;
    if sec_table_off + num_sections * 40 > bytes.len() {
        return Err(PeError::TruncatedSectionTable);
    }
    let mut sections = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let off = sec_table_off + i * 40;
        let raw_name = &bytes[off..off + 8];
        let name =
            String::from_utf8_lossy(raw_name.split(|&b| b == 0).next().unwrap_or(&[])).into_owned();
        let section = Section {
            name,
            virtual_size: u32_at(bytes, off + 8),
            virtual_addr: u32_at(bytes, off + 12),
            raw_size: u32_at(bytes, off + 16),
            raw_offset: u32_at(bytes, off + 20),
            characteristics: u32_at(bytes, off + 36),
        };
        let span = u64::from(section.virtual_size.max(section.raw_size));
        let image_end = u64::from(section.virtual_addr) + span;
        let raw_end = u64::from(section.raw_offset) + u64::from(section.raw_size);
        if (span != 0 && image_end > u64::from(size_of_image))
            || (section.raw_size != 0 && raw_end > bytes.len() as u64)
        {
            return Err(PeError::BadSectionRange { name: section.name });
        }
        sections.push(section);
    }

    let mut imports = Vec::new();
    // Shared across all descriptors so overlapping descriptors pointing at one
    // large thunk table cannot multiply into gigabytes of names.
    let mut thunk_budget = MAX_IMPORT_THUNKS;
    if import_dir_rva != 0 {
        if let (Some(mut desc_off), Some(limit)) = (
            rva_to_offset(&sections, import_dir_rva),
            section_file_end(bytes, &sections, import_dir_rva),
        ) {
            let mut descriptors = 0usize;
            // The descriptor array must end inside the file-backed section
            // that holds it; a missing null terminator must not walk into
            // the next section's bytes.
            while desc_off.checked_add(20).is_some_and(|end| end <= limit) {
                descriptors += 1;
                if descriptors > MAX_IMPORT_DESCRIPTORS {
                    return Err(PeError::ImportTableTooLarge {
                        limit: MAX_IMPORT_DESCRIPTORS,
                    });
                }
                let orig_first_thunk = u32_at(bytes, desc_off);
                let name_rva = u32_at(bytes, desc_off + 12);
                let first_thunk = u32_at(bytes, desc_off + 16);
                if name_rva == 0 {
                    break;
                }

                let dll_name = rva_to_offset(&sections, name_rva)
                    .map(|o| read_cstr(bytes, o))
                    .unwrap_or_default();

                let thunk_rva = if orig_first_thunk != 0 {
                    orig_first_thunk
                } else {
                    first_thunk
                };
                imports.push(ImportDll {
                    dll_name,
                    first_thunk_rva: first_thunk,
                    functions: read_thunk_names(bytes, &sections, thunk_rva, &mut thunk_budget)?,
                    delay_module_handle_rva: None,
                });
                desc_off += 20;
            }
        }
    }

    // Delay-load imports (#13): IMAGE_DELAYLOAD_DESCRIPTOR, 32 bytes each.
    // Only the RVA-based form (Attributes bit 0) that every modern linker emits.
    if delay_dir_rva != 0 {
        if let (Some(mut d_off), Some(limit)) = (
            rva_to_offset(&sections, delay_dir_rva),
            section_file_end(bytes, &sections, delay_dir_rva),
        ) {
            let mut descriptors = 0usize;
            while d_off.checked_add(32).is_some_and(|end| end <= limit) {
                descriptors += 1;
                if descriptors > MAX_IMPORT_DESCRIPTORS {
                    return Err(PeError::ImportTableTooLarge {
                        limit: MAX_IMPORT_DESCRIPTORS,
                    });
                }
                let attributes = u32_at(bytes, d_off);
                let field = |at: usize| delay_field_rva(attributes, u32_at(bytes, d_off + at), image_base);
                if u32_at(bytes, d_off + 4) == 0 {
                    break;
                }
                // The legacy form (Attributes bit 0 clear) holds VAs based at
                // the preferred `ImageBase`; a field that is not inside the
                // image is reported as 0 and the descriptor skipped.
                let (name_rva, handle_rva, iat_rva, int_rva) =
                    (field(4), field(8), field(12), field(16));
                if name_rva != 0 && iat_rva != 0 && int_rva != 0 {
                    let dll_name = rva_to_offset(&sections, name_rva)
                        .map(|o| read_cstr(bytes, o))
                        .unwrap_or_default();
                    imports.push(ImportDll {
                        dll_name,
                        first_thunk_rva: iat_rva,
                        functions: read_thunk_names(bytes, &sections, int_rva, &mut thunk_budget)?,
                        delay_module_handle_rva: Some(handle_rva),
                    });
                }
                d_off += 32;
            }
        }
    }

    // Parse Export Directory (#0) for companion title-local DLLs, including
    // ordinal-only exports and forwarder strings (RVAs inside the export directory).
    let mut exports = Vec::new();
    // An invalid directory range must not cause forwarder strings to be
    // interpreted as executable RVAs when the range wraps or exceeds the image.
    let valid_export_directory = export_dir_size >= 40
        && export_dir_rva != 0
        && export_dir_rva.checked_add(export_dir_size)
            .is_some_and(|end| end <= size_of_image);
    if valid_export_directory {
        if let Some(exp_off) = rva_to_offset(&sections, export_dir_rva) {
            if exp_off + 40 <= bytes.len() {
                let ord_base = u32_at(bytes, exp_off + 16);
                let num_funcs = (u32_at(bytes, exp_off + 20) as usize).min(65536);
                let num_names = (u32_at(bytes, exp_off + 24) as usize).min(65536);
                let funcs_rva = u32_at(bytes, exp_off + 28);
                let names_rva = u32_at(bytes, exp_off + 32);
                let ords_rva = u32_at(bytes, exp_off + 36);
                let exp_end_rva = export_dir_rva.checked_add(export_dir_size);

                // Each table must stay inside the file-backed section that
                // holds it, not merely inside the file.
                let funcs_limit = section_file_end(bytes, &sections, funcs_rva).unwrap_or(0);
                let names_limit = section_file_end(bytes, &sections, names_rva).unwrap_or(0);
                let ords_limit = section_file_end(bytes, &sections, ords_rva).unwrap_or(0);
                if let Some(f_off) = rva_to_offset(&sections, funcs_rva) {
                    let mut names_by_idx: std::collections::HashMap<usize, Vec<String>> =
                        std::collections::HashMap::new();
                    if let (Some(n_off), Some(o_off)) = (
                        rva_to_offset(&sections, names_rva),
                        rva_to_offset(&sections, ords_rva),
                    ) {
                        for i in 0..num_names {
                            if n_off + i * 4 + 4 > names_limit || o_off + i * 2 + 2 > ords_limit {
                                break;
                            }
                            let name_rva = u32_at(bytes, n_off + i * 4);
                            let ord_idx = u16_at(bytes, o_off + i * 2) as usize;
                            if ord_idx >= num_funcs {
                                continue;
                            }
                            if let Some(name) = read_export_name(bytes, &sections, name_rva) {
                                names_by_idx.entry(ord_idx).or_default().push(name);
                            }
                        }
                    }

                    for ord_idx in 0..num_funcs {
                        if f_off + ord_idx * 4 + 4 > funcs_limit {
                            break;
                        }
                        let fn_rva = u32_at(bytes, f_off + ord_idx * 4);
                        if fn_rva == 0 || fn_rva >= size_of_image {
                            continue;
                        }
                        let is_forwarder = export_dir_size > 0
                            && exp_end_rva
                                .is_some_and(|end| fn_rva >= export_dir_rva && fn_rva < end);
                        let (rva, forwarder) = if is_forwarder {
                            let fwd = exp_end_rva.and_then(|end| {
                                read_export_forwarder(bytes, &sections, fn_rva, end)
                            });
                            (0, fwd)
                        } else {
                            (fn_rva, None)
                        };
                        if is_forwarder && forwarder.is_none() {
                            continue;
                        }
                        let Some(ordinal) = ord_base.checked_add(ord_idx as u32) else {
                            continue;
                        };
                        if let Some(names) = names_by_idx.remove(&ord_idx) {
                            for name in names {
                                exports.push(ExportFunc {
                                    name,
                                    ordinal,
                                    rva,
                                    forwarder: forwarder.clone(),
                                });
                            }
                        } else {
                            exports.push(ExportFunc {
                                name: String::new(),
                                ordinal,
                                rva,
                                forwarder,
                            });
                        }
                    }
                }
            }
        }
    }

    Ok(Pe64Info {
        is_dll,
        image_base,
        entry_rva,
        size_of_image,
        size_of_headers,
        stack_reserve,
        reloc_dir_rva,
        reloc_dir_size,
        tls_dir_rva,
        tls_dir_size,
        exception_dir_rva,
        exception_dir_size,
        sections,
        imports,
        exports,
    })
}

/// An `IMAGE_DELAYLOAD_DESCRIPTOR` field as an RVA. Version 1 descriptors
/// (`Attributes` bit 0 set) hold RVAs; the legacy form holds VAs based at the
/// preferred image base. Returns 0 for an absent or out-of-range field.
fn delay_field_rva(attributes: u32, value: u32, image_base: u64) -> u32 {
    if attributes & 1 != 0 || value == 0 {
        return value;
    }
    u64::from(value)
        .checked_sub(image_base)
        .and_then(|rva| u32::try_from(rva).ok())
        .unwrap_or(0)
}

/// Prefix of the placeholder name [`read_thunk_names`] gives an import whose
/// hint/name entry cannot be read, so it is reported (and bound to a stub)
/// rather than dropped.
pub const INVALID_IMPORT_NAME_PREFIX: &str = "<invalid import name at RVA ";

/// Names of a 64-bit import name table: `ordinal#N` or the hint/name string.
///
/// Exactly one name per thunk, so `functions[i]` always belongs to IAT slot
/// `i`: an entry whose hint/name cannot be read (outside the file-backed
/// sections, unterminated, empty, or with the reserved bits 31..62 set)
/// becomes a placeholder rather than being skipped, which would shift every
/// later import into the wrong slot.
fn read_thunk_names(
    bytes: &[u8],
    sections: &[Section],
    thunk_rva: u32,
    budget: &mut usize,
) -> Result<Vec<String>, PeError> {
    let mut functions = Vec::new();
    let Some(mut t_off) = rva_to_offset(sections, thunk_rva) else {
        return Ok(functions);
    };
    // The table must end inside the file-backed section that holds it.
    let limit = section_file_end(bytes, sections, thunk_rva).unwrap_or(bytes.len());
    while t_off.checked_add(8).is_some_and(|end| end <= limit) {
        let entry = u64_at(bytes, t_off);
        if entry == 0 {
            break;
        }
        if *budget == 0 {
            return Err(PeError::ImportTableTooLarge {
                limit: MAX_IMPORT_THUNKS,
            });
        }
        *budget -= 1;
        if (entry >> 63) != 0 {
            functions.push(format!("ordinal#{}", entry & 0xffff));
        } else {
            let name = u32::try_from(entry)
                .ok()
                .filter(|&rva| rva & 0x8000_0000 == 0)
                .and_then(|rva| read_export_name(bytes, sections, rva.checked_add(2)?));
            functions.push(name.unwrap_or_else(|| {
                format!("{INVALID_IMPORT_NAME_PREFIX}{:#x}>", entry & 0x7fff_ffff_ffff_ffff)
            }));
        }
        t_off += 8;
    }
    Ok(functions)
}

/// Upper bound on import thunks across all descriptors of one image.
pub const MAX_IMPORT_THUNKS: usize = 1 << 18;

/// Upper bound on import (and, separately, delay-load) descriptors per image.
pub const MAX_IMPORT_DESCRIPTORS: usize = 4096;

/// File offset one past the last file-backed byte of the section containing
/// `rva`, clamped to the file length. `None` when `rva` is not file-backed.
pub(crate) fn section_file_end(bytes: &[u8], sections: &[Section], rva: u32) -> Option<usize> {
    let s = sections
        .iter()
        .find(|s| rva.checked_sub(s.virtual_addr).is_some_and(|r| r < s.raw_size))?;
    let end = usize::try_from(u64::from(s.raw_offset) + u64::from(s.raw_size)).ok()?;
    Some(end.min(bytes.len()))
}

/// Function ranges `(begin_rva, end_rva)` from the image's `.pdata`
/// (`RUNTIME_FUNCTION` array of 12-byte entries) in file `bytes`. Entries that
/// are empty, inverted, or lie outside `size_of_image` are dropped; a table
/// that does not fit its file-backed section yields only the entries that do.
pub fn runtime_function_ranges(bytes: &[u8], pe: &Pe64Info) -> Vec<(u32, u32)> {
    if pe.exception_dir_rva == 0 || pe.exception_dir_size < 12 {
        return Vec::new();
    }
    let Some(start) = rva_to_offset(&pe.sections, pe.exception_dir_rva) else {
        return Vec::new();
    };
    let Some(section_end) = section_file_end(bytes, &pe.sections, pe.exception_dir_rva) else {
        return Vec::new();
    };
    let end = start
        .saturating_add(pe.exception_dir_size as usize)
        .min(section_end);
    let mut out = Vec::new();
    let mut off = start;
    while off + 12 <= end {
        let (begin, finish) = (u32_at(bytes, off), u32_at(bytes, off + 4));
        if begin < finish && finish <= pe.size_of_image {
            out.push((begin, finish));
        }
        off += 12;
    }
    out
}

pub(crate) fn rva_to_offset(sections: &[Section], rva: u32) -> Option<usize> {
    for s in sections {
        // An RVA in the zero-filled virtual tail has no corresponding file
        // bytes. Mapping it to raw_offset + relative could read a different
        // section or unrelated trailing data as imports or exports.
        if let Some(relative) = rva.checked_sub(s.virtual_addr) {
            if relative < s.raw_size {
                return usize::try_from(u64::from(s.raw_offset) + u64::from(relative)).ok();
            }
        }
    }
    None
}

// Export names must terminate within the file-backed section. Otherwise a
// malformed name can read bytes from a different section or an appended file.
fn read_export_name(bytes: &[u8], sections: &[Section], rva: u32) -> Option<String> {
    let section = sections.iter().find(|s| rva >= s.virtual_addr && rva - s.virtual_addr < s.raw_size)?;
    let relative = rva - section.virtual_addr;
    let offset = usize::try_from(u64::from(section.raw_offset) + u64::from(relative)).ok()?;
    let length = usize::try_from(section.raw_size - relative).ok()?;
    let available = bytes.get(offset..offset.checked_add(length)?)?;
    let end = available.iter().position(|&b| b == 0)?;
    if end == 0 { return None; }
    Some(std::str::from_utf8(&available[..end]).ok()?.to_owned())
}

// Forwarder strings must be terminated within both the export directory and
// the file-backed section, rather than reading into unrelated file contents.
fn read_export_forwarder(bytes: &[u8], sections: &[Section], rva: u32, dir_end: u32) -> Option<String> {
    let section = sections.iter().find(|s| {
        rva >= s.virtual_addr && rva - s.virtual_addr < s.raw_size
    })?;
    let relative = rva - section.virtual_addr;
    let offset = usize::try_from(section.raw_offset.checked_add(relative)?).ok()?;
    let max_len = usize::try_from((dir_end.checked_sub(rva)?).min(section.raw_size - relative)).ok()?;
    let remaining = bytes.get(offset..)?.get(..max_len)?;
    let end = remaining.iter().position(|&byte| byte == 0)?;
    if end == 0 { return None; }
    let value = std::str::from_utf8(&remaining[..end]).ok()?;
    parse_forwarder(value)?;
    Some(value.to_string())
}

fn read_cstr(bytes: &[u8], off: usize) -> String {
    if off >= bytes.len() {
        return String::new();
    }
    let slice = &bytes[off..];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

pub(crate) fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}

pub(crate) fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

pub(crate) fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// Reject an entry point outside the image before mapping or invoking it.
/// A zero entry point is valid for images without initialization code.
pub fn validate_entry_rva(info: &Pe64Info) -> Result<(), PeError> {
    if info.entry_rva != 0 && info.entry_rva >= info.size_of_image {
        return Err(PeError::InvalidOptionalHeader);
    }
    Ok(())
}

/// Pre-allocation strict PE32+ layout validator: checks headers, entry point,
/// section virtual/raw bounds, non-overlapping virtual ranges, and relocation/TLS
/// data directory ranges against `size_of_image` and `file_len`.
pub fn validate_pe_layout_strict(info: &Pe64Info, file_len: usize) -> Result<(), PeError> {
    if info.size_of_headers == 0
        || info.size_of_headers > info.size_of_image
        || (info.size_of_headers as usize) > file_len
    {
        return Err(PeError::InvalidOptionalHeader);
    }
    if info.entry_rva != 0 && info.entry_rva >= info.size_of_image {
        return Err(PeError::InvalidOptionalHeader);
    }

    let mut spans: Vec<(u32, u32, &str)> = Vec::with_capacity(info.sections.len());
    for s in &info.sections {
        let span = s.virtual_size.max(s.raw_size);
        let Some(va_end) = s.virtual_addr.checked_add(span) else {
            return Err(PeError::BadSectionRange {
                name: s.name.clone(),
            });
        };
        if va_end > info.size_of_image {
            return Err(PeError::BadSectionRange {
                name: s.name.clone(),
            });
        }
        let Some(raw_end) = (s.raw_offset as usize).checked_add(s.raw_size as usize) else {
            return Err(PeError::BadSectionRange {
                name: s.name.clone(),
            });
        };
        if raw_end > file_len {
            return Err(PeError::BadSectionRange {
                name: s.name.clone(),
            });
        }
        if span > 0 {
            spans.push((s.virtual_addr, va_end, s.name.as_str()));
        }
    }

    spans.sort_unstable_by_key(|&(start, _, _)| start);
    for pair in spans.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(PeError::BadSectionRange {
                name: pair[1].2.to_string(),
            });
        }
    }

    for (rva, size) in [
        (info.reloc_dir_rva, info.reloc_dir_size),
        (info.tls_dir_rva, info.tls_dir_size),
    ] {
        if size > 0 {
            let Some(end) = rva.checked_add(size) else {
                return Err(PeError::InvalidOptionalHeader);
            };
            if end > info.size_of_image {
                return Err(PeError::InvalidOptionalHeader);
            }
        }
    }

    Ok(())
}

/// Parse `IMAGE_REL_BASED_DIR64` (type 10) relocation RVAs with strict bounds,
/// `u32` overflow, and odd-block-size OOB guards.
pub fn parse_dir64_relocations_checked(
    reloc_bytes: &[u8],
    size_of_image: u32,
) -> Result<Vec<u32>, &'static str> {
    const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
    const IMAGE_REL_BASED_DIR64: u16 = 10;

    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < reloc_bytes.len() {
        let Some(header_end) = cursor.checked_add(8) else {
            return Err("relocation cursor overflow");
        };
        if header_end > reloc_bytes.len() {
            return Err("truncated relocation block header");
        }
        let page_rva = u32_at(reloc_bytes, cursor);
        let block_size = u32_at(reloc_bytes, cursor + 4) as usize;
        if block_size < 8 {
            return Err("relocation block_size < 8");
        }
        let Some(block_end) = cursor.checked_add(block_size) else {
            return Err("relocation block_size overflow");
        };
        if block_end > reloc_bytes.len() {
            return Err("relocation block extends past directory");
        }
        // Guard against odd block_size trailing byte causing OOB u16 read.
        let entry_bytes = block_size - 8;
        let entry_count = entry_bytes / 2;
        for i in 0..entry_count {
            let entry = u16_at(reloc_bytes, cursor + 8 + i * 2);
            let kind = entry >> 12;
            let off = u32::from(entry & 0x0FFF);
            match kind {
                IMAGE_REL_BASED_ABSOLUTE => {}
                IMAGE_REL_BASED_DIR64 => {
                    let rva = page_rva
                        .checked_add(off)
                        .ok_or("relocation RVA overflow")?;
                    let end = rva
                        .checked_add(8)
                        .ok_or("relocation 64-bit target overflow")?;
                    if end > size_of_image {
                        return Err("relocation target exceeds SizeOfImage");
                    }
                    out.push(rva);
                }
                _ => {}
            }
        }
        cursor = block_end;
    }
    Ok(out)
}

/// Summary of applying `IMAGE_REL_BASED_DIR64` relocations with out-of-RVA-bounds skip.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RelocApplyReport {
    pub applied: usize,
    pub skipped_oob: usize,
}

/// Applies `IMAGE_REL_BASED_DIR64` relocations in `reloc_bytes` to `image` by `delta`.
/// Targets whose RVA overflows or extends past `image.len()` are **skipped** (never wrapped).
pub fn apply_dir64_relocations_skip_oob(
    image: &mut [u8],
    reloc_bytes: &[u8],
    delta: i64,
) -> Result<RelocApplyReport, &'static str> {
    const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
    const IMAGE_REL_BASED_DIR64: u16 = 10;

    let mut report = RelocApplyReport::default();
    let mut cursor = 0usize;
    let img_len = image.len();
    while cursor < reloc_bytes.len() {
        let Some(header_end) = cursor.checked_add(8) else {
            return Err("relocation cursor overflow");
        };
        if header_end > reloc_bytes.len() {
            return Err("truncated relocation block header");
        }
        let page_rva = u32_at(reloc_bytes, cursor);
        let block_size = u32_at(reloc_bytes, cursor + 4) as usize;
        if block_size < 8 {
            return Err("relocation block_size < 8");
        }
        let Some(block_end) = cursor.checked_add(block_size) else {
            return Err("relocation block_size overflow");
        };
        if block_end > reloc_bytes.len() {
            return Err("relocation block extends past directory");
        }
        let entry_count = (block_size - 8) / 2;
        for i in 0..entry_count {
            let entry = u16_at(reloc_bytes, cursor + 8 + i * 2);
            let kind = entry >> 12;
            let off = u32::from(entry & 0x0FFF);
            match kind {
                IMAGE_REL_BASED_ABSOLUTE => {}
                IMAGE_REL_BASED_DIR64 => {
                    let Some(rva) = page_rva.checked_add(off).map(|v| v as usize) else {
                        report.skipped_oob += 1;
                        continue;
                    };
                    let Some(end) = rva.checked_add(8) else {
                        report.skipped_oob += 1;
                        continue;
                    };
                    if end > img_len {
                        report.skipped_oob += 1;
                        continue;
                    }
                    let cur = u64::from_le_bytes(image[rva..end].try_into().unwrap());
                    let patched = cur.wrapping_add_signed(delta);
                    image[rva..end].copy_from_slice(&patched.to_le_bytes());
                    report.applied += 1;
                }
                _ => {}
            }
        }
        cursor = block_end;
    }
    Ok(report)
}

/// Top-of-memory checked range for instruction decoding within an image.
pub fn checked_insn_range(
    base: u64,
    offset: u64,
    len: usize,
    image_size: u64,
) -> Option<(u64, u64)> {
    let end_off = offset.checked_add(len as u64)?;
    if end_off > image_size {
        return None;
    }
    let start = base.checked_add(offset)?;
    let end = base.checked_add(end_off)?;
    Some((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_rva_mapping_rejects_zero_filled_tail_and_does_not_wrap() {
        let section = Section {
            name: ".data".into(),
            virtual_addr: 0x1000,
            virtual_size: 0x300,
            raw_offset: 0x400,
            raw_size: 0x100,
            characteristics: 0,
        };
        assert_eq!(
            rva_to_offset(std::slice::from_ref(&section), 0x10ff),
            Some(0x4ff)
        );
        assert_eq!(rva_to_offset(std::slice::from_ref(&section), 0x1100), None);
        assert_eq!(rva_to_offset(std::slice::from_ref(&section), 0x0fff), None);
        let large = Section {
            raw_offset: u32::MAX - 1,
            raw_size: 8,
            ..section
        };
        assert_eq!(
            rva_to_offset(&[large], 0x1004),
            usize::try_from(u64::from(u32::MAX) + 3).ok()
        );
    }

    fn sample_pe() -> Pe64Info {
        Pe64Info {
            is_dll: false,
            image_base: 0x14000_0000,
            entry_rva: 0x1000,
            size_of_image: 0x4000,
            size_of_headers: 0x400,
            stack_reserve: 0x10_0000,
            reloc_dir_rva: 0x3000,
            reloc_dir_size: 0x20,
            tls_dir_rva: 0,
            tls_dir_size: 0,
            exception_dir_rva: 0,
            exception_dir_size: 0,
            sections: vec![
                Section {
                    name: ".text".into(),
                    virtual_addr: 0x1000,
                    virtual_size: 0x1000,
                    raw_offset: 0x400,
                    raw_size: 0x1000,
                    characteristics: 0x6000_0020,
                },
                Section {
                    name: ".reloc".into(),
                    virtual_addr: 0x3000,
                    virtual_size: 0x1000,
                    raw_offset: 0x1400,
                    raw_size: 0x200,
                    characteristics: 0x4200_0040,
                },
            ],
            imports: Vec::new(),
            exports: Vec::new(),
        }
    }

    #[test]
    fn runtime_function_ranges_stop_at_section_end() {
        let mut pe = sample_pe();
        pe.exception_dir_rva = 0x31f4;
        pe.exception_dir_size = 24;
        let mut bytes = vec![0; 0x160c];
        bytes[0x15f4..0x15f8].copy_from_slice(&0x1000u32.to_le_bytes());
        bytes[0x15f8..0x15fc].copy_from_slice(&0x1010u32.to_le_bytes());
        // Plausible bytes after the section must not become another function.
        bytes[0x1600..0x1604].copy_from_slice(&0x1020u32.to_le_bytes());
        bytes[0x1604..0x1608].copy_from_slice(&0x1030u32.to_le_bytes());
        assert_eq!(runtime_function_ranges(&bytes, &pe), vec![(0x1000, 0x1010)]);
    }

    #[test]
    fn strict_layout_rejects_overlapping_sections() {
        let mut pe = sample_pe();
        assert!(validate_pe_layout_strict(&pe, 0x2000).is_ok());
        pe.sections[1].virtual_addr = 0x1800; // overlaps .text [0x1000..0x2000)
        assert!(validate_pe_layout_strict(&pe, 0x2000).is_err());
    }

    #[test]
    fn dir64_relocations_guard_odd_block_and_overflow() {
        // Valid block: page_rva=0x1000, block_size=11 (odd! 1 entry + 1 trailing pad byte)
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x1000u32.to_le_bytes());
        bytes.extend_from_slice(&11u32.to_le_bytes());
        bytes.extend_from_slice(&((10u16 << 12) | 0x010).to_le_bytes());
        bytes.push(0x00);
        let relocs = parse_dir64_relocations_checked(&bytes, 0x4000).unwrap();
        assert_eq!(relocs, vec![0x1010]);

        // Overflowing page_rva
        let mut bad = Vec::new();
        bad.extend_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
        bad.extend_from_slice(&10u32.to_le_bytes());
        bad.extend_from_slice(&((10u16 << 12) | 0x020).to_le_bytes());
        assert!(parse_dir64_relocations_checked(&bad, 0xFFFF_FFFF).is_err());
    }

    #[test]
    fn checked_insn_range_rejects_top_of_memory_wrap() {
        assert_eq!(checked_insn_range(0x1000, 0x10, 15, 0x100), Some((0x1010, 0x101F)));
        assert_eq!(checked_insn_range(u64::MAX - 4, 0, 8, 0x100), None);
        assert_eq!(checked_insn_range(0x1000, 0xF8, 16, 0x100), None);
    }

    #[test]
    fn header_write_target_guard_refuses_writes_inside_pe_headers() {
        let info = Pe64Info {
            is_dll: false,
            image_base: 0x1_4000_0000,
            entry_rva: 0x1000,
            size_of_image: 0x4000,
            size_of_headers: 0x400,
            stack_reserve: 0x10_0000,
            reloc_dir_rva: 0,
            reloc_dir_size: 0,
            tls_dir_rva: 0,
            tls_dir_size: 0,
            exception_dir_rva: 0,
            exception_dir_size: 0,
            sections: Vec::new(),
            imports: Vec::new(),
            exports: Vec::new(),
        };
        assert!(matches!(
            info.validate_write_target(HeaderWriteTarget::IatSlot, 0x200, 8),
            Err(PeError::WriteInsidePeHeaders { target: HeaderWriteTarget::IatSlot, .. })
        ));
        assert!(matches!(
            info.validate_write_target(HeaderWriteTarget::DelayLoadModuleHandle, 0x3F8, 8),
            Err(PeError::WriteInsidePeHeaders { target: HeaderWriteTarget::DelayLoadModuleHandle, .. })
        ));
        assert!(matches!(
            info.validate_write_target(HeaderWriteTarget::TlsIndex, 0x0, 4),
            Err(PeError::WriteInsidePeHeaders { target: HeaderWriteTarget::TlsIndex, .. })
        ));
        assert!(info.validate_write_target(HeaderWriteTarget::IatSlot, 0x400, 8).is_ok());
        assert!(info.validate_write_target(HeaderWriteTarget::TlsIndex, 0x1000, 4).is_ok());
        assert!(info.validate_write_target(HeaderWriteTarget::IatSlot, 0x3FF8, 16).is_err());
    }

    #[test]
    fn parses_named_ordinal_only_and_forwarded_exports() {
        // Build a minimal PE32+ with a .rdata section at RVA 0x2000 (raw 0x400)
        // containing an Export Directory (size 0x100) with:
        // - ordinal 10 (idx 0): named "NamedFn" -> RVA 0x1010
        // - ordinal 11 (idx 1): ordinal-only -> RVA 0x1020
        // - ordinal 12 (idx 2): named "FwdByName" -> forwarder "KERNEL32.GetTickCount"
        // - ordinal 13 (idx 3): ordinal-only -> forwarder "OTHER.#42"
        let mut pe = vec![0u8; 0x800];
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        pe[0x80 + 6..0x80 + 8].copy_from_slice(&1u16.to_le_bytes()); // 1 section
        pe[0x80 + 20..0x80 + 22].copy_from_slice(&240u16.to_le_bytes()); // opt header size
        pe[0x80 + 22..0x80 + 24].copy_from_slice(&0x2000u16.to_le_bytes()); // IMAGE_FILE_DLL
        let opt = 0x80 + 24;
        pe[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes()); // PE32+
        pe[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
        pe[opt + 60..opt + 64].copy_from_slice(&0x400u32.to_le_bytes()); // SizeOfHeaders
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
        // Export Directory (#0): RVA 0x2000, size 0x100
        pe[opt + 112..opt + 116].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[opt + 116..opt + 120].copy_from_slice(&0x100u32.to_le_bytes());

        // Section header at opt + 240: .rdata VA=0x2000, VSize=0x400, RawOff=0x400, RawSize=0x400
        let sec = opt + 240;
        pe[sec..sec + 6].copy_from_slice(b".rdata");
        pe[sec + 8..sec + 12].copy_from_slice(&0x400u32.to_le_bytes());
        pe[sec + 12..sec + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[sec + 16..sec + 20].copy_from_slice(&0x400u32.to_le_bytes());
        pe[sec + 20..sec + 24].copy_from_slice(&0x400u32.to_le_bytes());

        // Export directory at raw 0x400 (RVA 0x2000)
        let exp = 0x400;
        pe[exp + 16..exp + 20].copy_from_slice(&10u32.to_le_bytes()); // Base = 10
        pe[exp + 20..exp + 24].copy_from_slice(&4u32.to_le_bytes()); // NumberOfFunctions = 4
        pe[exp + 24..exp + 28].copy_from_slice(&2u32.to_le_bytes()); // NumberOfNames = 2
        pe[exp + 28..exp + 32].copy_from_slice(&0x2040u32.to_le_bytes()); // AddressOfFunctions
        pe[exp + 32..exp + 36].copy_from_slice(&0x2060u32.to_le_bytes()); // AddressOfNames
        pe[exp + 36..exp + 40].copy_from_slice(&0x2070u32.to_le_bytes()); // AddressOfNameOrdinals

        // AddressOfFunctions at +0x40 (RVA 0x2040)
        pe[exp + 0x40..exp + 0x44].copy_from_slice(&0x1010u32.to_le_bytes());
        pe[exp + 0x44..exp + 0x48].copy_from_slice(&0x1020u32.to_le_bytes());
        pe[exp + 0x48..exp + 0x4C].copy_from_slice(&0x2090u32.to_le_bytes()); // forwarder in dir
        pe[exp + 0x4C..exp + 0x50].copy_from_slice(&0x20B0u32.to_le_bytes()); // forwarder in dir

        // AddressOfNames at +0x60 (RVA 0x2060)
        pe[exp + 0x60..exp + 0x64].copy_from_slice(&0x2078u32.to_le_bytes()); // "NamedFn"
        pe[exp + 0x64..exp + 0x68].copy_from_slice(&0x2080u32.to_le_bytes()); // "FwdByName"

        // AddressOfNameOrdinals at +0x70 (RVA 0x2070)
        pe[exp + 0x70..exp + 0x72].copy_from_slice(&0u16.to_le_bytes());
        pe[exp + 0x72..exp + 0x74].copy_from_slice(&2u16.to_le_bytes());

        // Strings
        pe[exp + 0x78..exp + 0x80].copy_from_slice(b"NamedFn\0");
        pe[exp + 0x80..exp + 0x8A].copy_from_slice(b"FwdByName\0");
        pe[exp + 0x90..exp + 0xA6].copy_from_slice(b"KERNEL32.GetTickCount\0");
        pe[exp + 0xB0..exp + 0xBA].copy_from_slice(b"OTHER.#42\0");

        let parsed = parse_pe64(&pe).expect("parse_pe64");
        assert_eq!(parsed.export_rva("NamedFn"), Some(0x1010));
        assert_eq!(parsed.export_rva("ordinal#11"), Some(0x1020));
        // A name cannot continue into bytes beyond its section, even if a
        // terminating NUL exists immediately afterward in the file.
        let mut malformed_name = pe.clone();
        malformed_name[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes());
        malformed_name[exp + 0x60..exp + 0x64].copy_from_slice(&0x21ffu32.to_le_bytes());
        malformed_name[0x5ff] = b'X';
        malformed_name[0x600] = 0;
        let parsed_name = parse_pe64(&malformed_name).unwrap();
        assert!(parsed_name.export_entry("X").is_none());
        assert_eq!(parsed_name.export_rva("ordinal#10"), Some(0x1010));
        // Forwarded exports must NOT return a code RVA!
        assert_eq!(parsed.export_rva("FwdByName"), None);
        assert_eq!(parsed.export_rva("ordinal#13"), None);

        let fwd_named = parsed.export_entry("FwdByName").expect("FwdByName");
        assert_eq!(fwd_named.forwarder.as_deref(), Some("KERNEL32.GetTickCount"));
        assert_eq!(
            parse_forwarder(fwd_named.forwarder.as_deref().unwrap()),
            Some(("kernel32.dll".to_string(), "GetTickCount".to_string()))
        );

        let fwd_ord = parsed.export_entry("ordinal#13").expect("ordinal#13");
        assert_eq!(fwd_ord.forwarder.as_deref(), Some("OTHER.#42"));
        assert_eq!(
            parse_forwarder(fwd_ord.forwarder.as_deref().unwrap()),
            Some(("other.dll".to_string(), "ordinal#42".to_string()))
        );

        // An exported address must lie inside the mapped image, and an
        // overflowing or out-of-image export directory must not turn its
        // forwarder strings into apparently callable code addresses.
        let mut malformed = pe.clone();
        malformed[exp + 0x40..exp + 0x44].copy_from_slice(&0x4000u32.to_le_bytes());
        assert!(parse_pe64(&malformed).unwrap().export_entry("NamedFn").is_none());
        for size in [0xffff_ffffu32, 0x3000, 39] {
            let mut malformed = pe.clone();
            malformed[opt + 116..opt + 120].copy_from_slice(&size.to_le_bytes());
            assert!(parse_pe64(&malformed).unwrap().exports.is_empty());
        }

        // An overflowing ordinal base must not alias a low ordinal.
        pe[exp + 16..exp + 20].copy_from_slice(&65535u32.to_le_bytes());
        let parsed = parse_pe64(&pe).unwrap();
        assert_eq!(parsed.export_rva("ordinal#65535"), Some(0x1010));
        assert!(parsed.export_entry("ordinal#0").is_none());
        assert!(parsed.export_entry("ordinal#1").is_none());
        assert_eq!(parsed.export_entry("FwdByName").unwrap().ordinal, 65537);

        // A forwarder with its terminator beyond the export directory is invalid.
        pe[exp + 16..exp + 20].copy_from_slice(&10u32.to_le_bytes());
        pe[opt + 116..opt + 120].copy_from_slice(&0xA0u32.to_le_bytes());
        let parsed = parse_pe64(&pe).unwrap();
        assert!(parsed.export_entry("FwdByName").is_none());
    }

    #[test]
    fn unreadable_import_names_keep_their_iat_slot() {
        use crate::testpe::{RDATA, TestPe, at};
        let mut pe = TestPe::default();
        // Descriptor (+ null terminator), ILT at 0x40, IAT at 0x80, names after.
        let desc = [RDATA + 0x40, 0, 0, RDATA + 0xC0, RDATA + 0x80]
            .map(u32::to_le_bytes)
            .concat();
        at(&mut pe.rdata, 0, &desc);
        let ilt = [
            u64::from(RDATA + 0xD0),
            0x7000,              // outside every section
            0x1_0000_2000,       // reserved bits set
            (1u64 << 63) | 9,    // by ordinal
            u64::from(RDATA + 0xE0),
            0,
        ]
        .map(u64::to_le_bytes)
        .concat();
        at(&mut pe.rdata, 0x40, &ilt);
        at(&mut pe.rdata, 0x80, &ilt);
        at(&mut pe.rdata, 0xC0, b"title.dll\0");
        at(&mut pe.rdata, 0xD2, b"First\0");
        at(&mut pe.rdata, 0xE2, b"Last\0");
        pe.dirs = vec![(1, RDATA, 40)];
        let parsed = parse_pe64(&pe.build()).unwrap();
        let funcs = &parsed.imports[0].functions;
        assert_eq!(funcs.len(), 5, "{funcs:?}");
        assert_eq!(funcs[0], "First");
        assert!(funcs[1].starts_with(INVALID_IMPORT_NAME_PREFIX), "{}", funcs[1]);
        assert!(funcs[2].starts_with(INVALID_IMPORT_NAME_PREFIX), "{}", funcs[2]);
        assert_eq!(funcs[3], "ordinal#9");
        assert_eq!(funcs[4], "Last");
    }

    #[test]
    fn delay_load_fields_convert_legacy_vas_to_rvas() {
        let base = 0x1_4000_0000u64;
        assert_eq!(delay_field_rva(1, 0x2000, base), 0x2000);
        assert_eq!(delay_field_rva(0, 0, base), 0);
        // Legacy VA fields are 32-bit, so only a low image base can hold them.
        assert_eq!(delay_field_rva(0, 0x0040_2000, 0x0040_0000), 0x2000);
        assert_eq!(delay_field_rva(0, 0x2000, 0x0040_0000), 0);
        assert_eq!(delay_field_rva(0, 0x2000, base), 0);
    }

    #[test]
    fn thunk_walk_stops_at_section_end_and_budget_is_enforced() {
        // One section holding a thunk table with no terminator: the walk must
        // stop at the section's raw end, not run into trailing file bytes.
        let sections = vec![Section {
            name: ".idata".into(),
            virtual_addr: 0x1000,
            virtual_size: 0x10,
            raw_offset: 0x10,
            raw_size: 0x10,
            characteristics: 0,
        }];
        let mut bytes = vec![0u8; 0x100];
        for i in 0..2 {
            bytes[0x10 + i * 8..0x18 + i * 8].copy_from_slice(&(1u64 << 63 | 5).to_le_bytes());
        }
        // Non-zero bytes after the section must not be consumed.
        for i in 0..4 {
            bytes[0x20 + i * 8..0x28 + i * 8].copy_from_slice(&(1u64 << 63 | 7).to_le_bytes());
        }
        let mut budget = 100;
        let names = read_thunk_names(&bytes, &sections, 0x1000, &mut budget).unwrap();
        assert_eq!(names, vec!["ordinal#5", "ordinal#5"]);
        assert_eq!(budget, 98);
        let mut budget = 1;
        assert!(matches!(
            read_thunk_names(&bytes, &sections, 0x1000, &mut budget),
            Err(PeError::ImportTableTooLarge { .. })
        ));
    }

    /// Descriptors fill `.rdata` to its last whole slot and the section ends
    /// without a terminator, while `.data` (next in the file) opens with one
    /// more plausible descriptor: the walk must stop at the section end.
    #[test]
    fn import_descriptor_walk_stops_at_the_end_of_its_section() {
        use crate::testpe::{DATA, RDATA, TestPe, at};
        let mut pe = TestPe::default();
        at(&mut pe.rdata, 0x10, b"a.dll ");
        let desc = [0u32, 0, 0, RDATA + 0x10, RDATA + 0x20].map(u32::to_le_bytes).concat();
        for i in 0..12 {
            at(&mut pe.rdata, 0x100 + i * 20, &desc);
        }
        // 16 non-zero spare bytes: a 13th descriptor would straddle into `.data`.
        at(&mut pe.rdata, 0x1F0, &[0xFF; 16]);
        at(&mut pe.data, 0, &desc);
        at(&mut pe.data, 0x10, b"leak ");
        pe.dirs = vec![(1, RDATA + 0x100, 260)];
        let info = parse_pe64(&pe.build()).unwrap();
        assert_eq!(info.imports.len(), 12);
        assert!(info.imports.iter().all(|d| d.dll_name == "a.dll"));
        let _ = DATA;
    }

    #[test]
    fn delay_descriptor_walk_stops_at_the_end_of_its_section() {
        use crate::testpe::{RDATA, TestPe, at};
        let mut pe = TestPe::default();
        at(&mut pe.rdata, 0x10, b"d.dll ");
        let desc = [1u32, RDATA + 0x10, RDATA + 0x18, RDATA + 0x20, RDATA + 0x30, 0, 0, 0]
            .map(u32::to_le_bytes)
            .concat();
        // Last 32-byte slot of `.rdata`; `.data` begins with an identical one.
        at(&mut pe.rdata, 0x1E0, &desc);
        at(&mut pe.data, 0, &desc);
        pe.dirs = vec![(13, RDATA + 0x1E0, 64)];
        let info = parse_pe64(&pe.build()).unwrap();
        let delay: Vec<_> = info
            .imports
            .iter()
            .filter(|d| d.delay_module_handle_rva.is_some())
            .collect();
        assert_eq!(delay.len(), 1);
        assert_eq!(delay[0].dll_name, "d.dll");
    }

    #[test]
    fn unterminated_descriptor_at_the_section_end_is_not_read_past_it() {
        use crate::testpe::{RDATA, TestPe, at};
        // Directory starts 8 bytes before the end of `.rdata`: no whole
        // descriptor fits in the section, however the next bytes look.
        let mut pe = TestPe::default();
        at(&mut pe.data, 0, &[0xFF; 40]);
        pe.dirs = vec![(1, RDATA + 0x1F8, 40)];
        let info = parse_pe64(&pe.build()).unwrap();
        assert!(info.imports.is_empty());
    }

    #[test]
    fn export_tables_cannot_extend_past_their_section() {
        use crate::testpe::{RDATA, TestPe, at};
        let mut pe = TestPe::default();
        pe.dll = true;
        // Export directory at the very end of `.rdata`: functions table
        // claims 3 entries but only one fits before the section ends.
        let dir = 0x1D0usize;
        let hdr = [0u32, 0, 0, 0, 1, 3, 0, RDATA + 0x1FC, 0, 0]
            .map(u32::to_le_bytes)
            .concat();
        at(&mut pe.rdata, dir, &hdr);
        at(&mut pe.rdata, 0x1FC, &0x1000u32.to_le_bytes());
        // The words after the section end (in `.data`) look like valid RVAs.
        at(&mut pe.data, 0, &[0x00, 0x10, 0, 0, 0x04, 0x10, 0, 0]);
        pe.dirs = vec![(0, RDATA + dir as u32, 0x30)];
        let info = parse_pe64(&pe.build()).unwrap();
        assert_eq!(info.exports.len(), 1);
        assert_eq!(info.exports[0].ordinal, 1);
    }
}
