//! Read-only Microsoft Connected Storage format 14 import. Field layouts
//! follow the public GPSaveConverter Xbox Save Format notes, cross-checked
//! against the XSEmu launcher-wgs-format reference.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use crate::gdk_save::{QUOTA_BYTES, import_blobs, is_reparse_point, plain_directory};

const INDEX_LIMIT: u64 = 16 << 20;
const CONTAINER_LIMIT: u32 = 4096;
const BLOB_LIMIT: u32 = 1024;
const RECORD_SIZE: usize = 160;

pub(crate) struct Entry {
    pub name: String,
    display: String,
    pub folder: [u8; 16],
    table: u8,
    pub declared_size: u64,
}

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, count: usize) -> io::Result<&'a [u8]> {
        let (part, rest) = self
            .0
            .split_at_checked(count)
            .ok_or_else(|| invalid("truncated WGS record"))?;
        self.0 = rest;
        Ok(part)
    }

    fn number(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn text(&mut self, max_units: u32) -> io::Result<String> {
        let units = self.number()?;
        if units > max_units {
            return Err(invalid("WGS name exceeds the supported length"));
        }
        utf16(self.take(units as usize * 2)?, false)
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn utf16(bytes: &[u8], padded: bool) -> io::Result<String> {
    let units = bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]));
    let units: Vec<_> = units.take_while(|&unit| !padded || unit != 0).collect();
    let name = String::from_utf16(&units).map_err(|_| invalid("invalid UTF-16 in WGS record"))?;
    if name.contains('\0') {
        return Err(invalid("invalid NUL in WGS name"));
    }
    Ok(name)
}

pub(crate) fn parse_index(bytes: &[u8]) -> io::Result<Vec<Entry>> {
    let mut cursor = Cursor(bytes);
    if cursor.number()? != 14 {
        return Err(invalid("unsupported WGS index version"));
    }
    let count = cursor.number()?;
    if count > CONTAINER_LIMIT {
        return Err(invalid("WGS container count exceeds the supported limit"));
    }
    cursor.text(4096)?; // process
    cursor.text(4096)?; // package
    cursor.take(12)?; // FILETIME and sync state
    cursor.text(4096)?; // root ID
    cursor.take(8)?; // quota

    let mut entries = Vec::with_capacity(count as usize);
    let mut names = BTreeSet::new();
    let mut folders = BTreeSet::new();
    for _ in 0..count {
        let name = cursor.text(255)?;
        let display = cursor.text(127)?;
        cursor.text(256)?; // ETag
        let table = cursor.take(1)?[0];
        let state = cursor.number()?;
        let folder: [u8; 16] = cursor.take(16)?.try_into().unwrap();
        cursor.take(16)?; // FILETIME and reserved field
        let declared_size = u64::from_le_bytes(cursor.take(8)?.try_into().unwrap());
        if state == 3 {
            continue;
        }
        if name.is_empty()
            || !names.insert(name.clone())
            || folder == [0; 16]
            || !folders.insert(folder)
        {
            return Err(invalid(
                "WGS index contains an invalid or duplicate container",
            ));
        }
        entries.push(Entry {
            display: if display.is_empty() {
                name.clone()
            } else {
                display
            },
            name,
            folder,
            table,
            declared_size,
        });
    }
    if !cursor.0.is_empty() {
        return Err(invalid("trailing data in WGS index"));
    }
    Ok(entries)
}

fn read_regular(path: &Path, max: u64) -> io::Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || is_reparse_point(&metadata) || metadata.len() > max {
        return Err(invalid(
            "WGS entry is linked, oversized, or not a regular file",
        ));
    }
    let mut bytes = Vec::new();
    File::open(path)?.take(max + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != metadata.len() {
        return Err(invalid("WGS entry changed while being read"));
    }
    Ok(bytes)
}

fn guid_path(parent: &Path, guid: [u8; 16]) -> io::Result<PathBuf> {
    const BYTE_ORDER: [usize; 16] = [3, 2, 1, 0, 5, 4, 7, 6, 8, 9, 10, 11, 12, 13, 14, 15];
    let compact = BYTE_ORDER
        .iter()
        .map(|&i| format!("{:02X}", guid[i]))
        .collect::<String>();
    let braced = format!(
        "{{{}-{}-{}-{}-{}}}",
        &compact[..8],
        &compact[8..12],
        &compact[12..16],
        &compact[16..20],
        &compact[20..]
    );
    let mut selected = None;
    for entry in fs::read_dir(parent)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.to_str().is_some_and(|name| {
            name.eq_ignore_ascii_case(&compact) || name.eq_ignore_ascii_case(&braced)
        }) && selected.replace(entry.path()).is_some()
        {
            return Err(invalid("ambiguous WGS GUID file name"));
        }
    }
    selected.ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "WGS GUID entry not found"))
}

fn index(root: &Path) -> io::Result<Vec<Entry>> {
    // A selected tree may itself be below a linked directory. Reject that
    // before resolving filenames from an untrusted index.
    for ancestor in root.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        plain_directory(ancestor)?;
    }
    parse_index(&read_regular(&root.join("containers.index"), INDEX_LIMIT)?)
}

/// Lists logical names and declared sizes without reading the blobs.
pub fn list(root: &Path) -> io::Result<Vec<(String, u64)>> {
    Ok(index(root)?
        .into_iter()
        .map(|entry| (entry.name, entry.declared_size))
        .collect())
}

/// Imports one complete WGS container through the regular save transaction.
pub fn import(
    root: &Path,
    source: &Path,
    name: &str,
    replace: bool,
) -> io::Result<Option<PathBuf>> {
    let entry = index(source)?
        .into_iter()
        .find(|entry| entry.name == name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "WGS container not found"))?;
    if entry.declared_size > QUOTA_BYTES as u64 {
        return Err(invalid("WGS container exceeds the Strata save quota"));
    }
    let folder = guid_path(source, entry.folder)?;
    plain_directory(&folder)?;
    let table = read_regular(
        &folder.join(format!("container.{}", entry.table)),
        (8 + RECORD_SIZE * BLOB_LIMIT as usize) as u64,
    )?;
    let mut cursor = Cursor(&table);
    if cursor.number()? != 4 {
        return Err(invalid("unsupported WGS blob table version"));
    }
    let count = cursor.number()?;
    if count > BLOB_LIMIT || cursor.0.len() != count as usize * RECORD_SIZE {
        return Err(invalid("invalid WGS blob table size"));
    }
    let mut remaining = QUOTA_BYTES as u64;
    let mut blobs = BTreeMap::new();
    for _ in 0..count {
        let name = utf16(cursor.take(128)?, true)?;
        cursor.take(16)?; // cloud copy
        let local: [u8; 16] = cursor.take(16)?.try_into().unwrap();
        if local == [0; 16] || name.is_empty() || blobs.contains_key(&name) {
            return Err(invalid("WGS blob has no local data or a valid unique name"));
        }
        let bytes = read_regular(&guid_path(&folder, local)?, remaining)?;
        remaining -= bytes.len() as u64;
        blobs.insert(name, bytes);
    }
    import_blobs(root, name, entry.display, blobs, replace)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(data: &mut Vec<u8>, value: &str) {
        let units: Vec<_> = value.encode_utf16().collect();
        data.extend_from_slice(&(units.len() as u32).to_le_bytes());
        data.extend(units.into_iter().flat_map(u16::to_le_bytes));
    }

    #[test]
    fn imports_exact_local_bytes_and_preserves_the_previous_save_on_failure() {
        let base = std::env::temp_dir().join(format!("strata-wgs-fixture-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let source = base.join("source");
        let target = base.join("target");
        let folder = source.join("00112233445566778899AABBCCDDEEFF");
        fs::create_dir_all(&folder).unwrap();
        let mut index = Vec::new();
        for value in [14u32, 1] {
            index.extend_from_slice(&value.to_le_bytes());
        }
        text(&mut index, "test-process");
        text(&mut index, "test-package");
        index.extend_from_slice(&[0; 12]);
        text(&mut index, "root");
        index.extend_from_slice(&[0; 8]);
        text(&mut index, "synthetic-slot");
        text(&mut index, "Synthetic Slot");
        text(&mut index, "");
        index.push(2);
        index.extend_from_slice(&[0; 4]);
        index.extend_from_slice(&[
            0x33, 0x22, 0x11, 0x00, 0x55, 0x44, 0x77, 0x66, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ]);
        index.extend_from_slice(&[0; 16]);
        index.extend_from_slice(&3u64.to_le_bytes());
        fs::write(source.join("containers.index"), &index).unwrap();

        let mut table = vec![0; 8 + RECORD_SIZE];
        table[..4].copy_from_slice(&4u32.to_le_bytes());
        table[4..8].copy_from_slice(&1u32.to_le_bytes());
        for (i, unit) in "blob".encode_utf16().enumerate() {
            table[8 + i * 2..10 + i * 2].copy_from_slice(&unit.to_le_bytes());
        }
        table[8 + 128..8 + 144].fill(2); // cloud GUID must be ignored
        table[8 + 144..8 + 160].fill(1);
        fs::write(folder.join("container.2"), table).unwrap();
        let blob = folder.join("{01010101-0101-0101-0101-010101010101}");
        fs::write(&blob, [0x00, 0xff, 0x80]).unwrap();
        assert_eq!(list(&source).unwrap(), [("synthetic-slot".to_owned(), 3)]);
        assert!(
            import(&target, &source, "synthetic-slot", false)
                .unwrap()
                .is_none()
        );
        let mut original = Vec::new();
        crate::gdk_save::export_container(&target, "synthetic-slot", &mut original).unwrap();
        assert!(original.ends_with(&[0x00, 0xff, 0x80]));
        fs::remove_file(blob).unwrap();
        assert!(import(&target, &source, "synthetic-slot", true).is_err());
        let mut after = Vec::new();
        crate::gdk_save::export_container(&target, "synthetic-slot", &mut after).unwrap();
        assert_eq!(original, after);
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn save_integrity_fallback_retains_last_complete_version() {
        let mut store = SaveIntegrityStore::default();
        store.commit_complete("slot0", vec![1, 2, 3, 4], 4).unwrap();
        // Truncated write (2 bytes vs 4 expected) must be rejected and keep v1 intact.
        assert!(store.commit_complete("slot0", vec![9, 9], 4).is_err());
        let loaded = store.load_latest_complete("slot0").unwrap();
        assert_eq!(loaded.version, 1);
        assert_eq!(loaded.data, vec![1, 2, 3, 4]);

        // Valid v2 replaces active while retaining v1 as fallback.
        store.commit_complete("slot0", vec![5, 6, 7, 8], 4).unwrap();
        let loaded2 = store.load_latest_complete("slot0").unwrap();
        assert_eq!(loaded2.version, 2);
        assert_eq!(loaded2.data, vec![5, 6, 7, 8]);
    }
}

/// One validated, complete save blob version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveVersion {
    pub version: u64,
    pub data: Vec<u8>,
    pub expected_len: usize,
}

/// Save-game integrity fallback store: retains the last complete save version
/// for each slot so a missing or truncated write never destroys the player's
/// previous good save.
#[derive(Debug, Default)]
pub struct SaveIntegrityStore {
    current: BTreeMap<String, SaveVersion>,
    previous: BTreeMap<String, SaveVersion>,
}

impl SaveIntegrityStore {
    /// Commit a new save blob if and only if it is non-empty and matches `expected_len`.
    /// On failure, the existing complete version is left untouched.
    pub fn commit_complete(
        &mut self,
        slot: &str,
        data: Vec<u8>,
        expected_len: usize,
    ) -> io::Result<u64> {
        if expected_len == 0 || data.len() != expected_len {
            return Err(invalid(
                "save blob is missing or truncated; retaining last complete version",
            ));
        }
        let next_ver = self.current.get(slot).map_or(1, |v| v.version + 1);
        if let Some(prev) = self.current.remove(slot) {
            self.previous.insert(slot.to_string(), prev);
        }
        self.current.insert(
            slot.to_string(),
            SaveVersion {
                version: next_ver,
                data,
                expected_len,
            },
        );
        Ok(next_ver)
    }

    /// Load the latest complete version for `slot`, falling back to the previous
    /// complete version if the current entry is missing or corrupted.
    pub fn load_latest_complete(&self, slot: &str) -> Option<&SaveVersion> {
        if let Some(cur) = self.current.get(slot)
            && cur.data.len() == cur.expected_len
            && !cur.data.is_empty()
        {
            return Some(cur);
        }
        self.previous
            .get(slot)
            .filter(|v| v.data.len() == v.expected_len && !v.data.is_empty())
    }
}
