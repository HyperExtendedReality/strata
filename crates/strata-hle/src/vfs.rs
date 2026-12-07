//! Virtual File System (VFS) mapping Xbox Series X|S virtual drives
//! (`G:\` / `D:\` title storage, `T:\` temp, `S:\` persistent local storage)
//! to host Windows directories.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// The VFS the title's file imports go through (see [`crate::files`]).
pub fn global() -> &'static RwLock<Vfs> {
    static VFS: OnceLock<RwLock<Vfs>> = OnceLock::new();
    VFS.get_or_init(|| RwLock::new(Vfs::new()))
}

static MODS_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_mods_enabled(enabled: bool) {
    MODS_ENABLED.store(enabled, Ordering::Release);
}

pub fn mods_enabled() -> bool {
    MODS_ENABLED.load(Ordering::Acquire)
}

#[derive(Debug, Default, Clone)]
pub struct Vfs {
    /// Uppercase drive letter (e.g. `'D'`, `'S'`) -> host root folder.
    mounts: HashMap<char, PathBuf>,
    /// Copy-on-write upper folders of read-only drives: writes, new files and
    /// deletions land here; the mounted folder is never modified.
    overlays: HashMap<char, PathBuf>,
    /// Optional opt-in read-only `mods/` overlay root (`STRATA_MODS=1`).
    mods_root: Option<PathBuf>,
}

/// What a path-taking call does with the path ([`Vfs::rewrite_for`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    /// Reads or queries what is there.
    Read,
    /// Opens for writing and keeps the contents (copy-up first).
    Modify,
    /// Creates or replaces (no copy-up needed).
    Create,
    /// Deletes a file.
    Delete,
    /// Removes a directory.
    RemoveDir,
}

static REWRITES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub fn operation_counts() -> [u64; 5] {
    std::array::from_fn(|index| REWRITES[index].load(Ordering::Relaxed))
}

/// Marker beside an upper path: the lower file is deleted.
const WHITEOUT: &str = ".strata-whiteout";

/// Marker inside an upper directory recreated over a deleted lower one: the
/// lower directory's entries stay hidden.
const OPAQUE: &str = ".strata-opaque";

/// Windows error codes the overlay reports through [`std::io::Error`].
const ERROR_ACCESS_DENIED: i32 = 5;
const ERROR_DIR_NOT_EMPTY: i32 = 145;

/// Why an overlay directory enumeration produced no listing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnumerateError {
    /// The directory is not visible in any layer (`ERROR_PATH_NOT_FOUND`).
    PathNotFound,
    /// The directory resolves outside its mount (`ERROR_ACCESS_DENIED`).
    Denied,
}

/// A merged directory entry returned by [`Vfs::enumerate_overlay_dir`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergedDirEntry {
    pub name: String,
    pub host_path: PathBuf,
    pub is_dir: bool,
    pub len: u64,
}

/// Case-insensitive Win32-style wildcard matcher (`*` and `?`), with the
/// `FindFirstFile` conventions that `*.*` matches every name and a pattern
/// ending in `.` also matches names without an extension.
pub(crate) fn wildcard_match_ci(pattern: &str, text: &str) -> bool {
    if pattern == "*.*" {
        return true;
    }
    if let Some(stem) = pattern.strip_suffix('.')
        && !text.contains('.')
        && wildcard_match_plain(stem, text)
    {
        return true;
    }
    wildcard_match_plain(pattern, text)
}

/// Case folding for overlay name comparisons (Unicode simple lowercase).
fn fold_case(name: &str) -> String {
    name.to_lowercase()
}

fn wildcard_match_plain(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = fold_case(pattern).chars().collect();
    let t: Vec<char> = fold_case(text).chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Staged overlay mutation; deleting stages a whiteout before the host call,
/// and dropping an uncommitted transaction rolls back staged entries.
#[derive(Debug)]
pub struct OverlayTxn {
    target: PathBuf,
    intent: Intent,
    whiteout: Option<PathBuf>,
    visible_exists: bool,
    staged_file: Option<PathBuf>,
    staged_dir: Option<PathBuf>,
    /// A newly created delete whiteout, removed if the host mutation fails.
    staged_whiteout: Option<PathBuf>,
    /// Marker files removed from an upper directory before removing it;
    /// recreated if the host call fails.
    cleared_markers: Vec<PathBuf>,
    /// The (hidden) lower entry is a directory: recreating it over a whiteout
    /// must keep its entries hidden.
    lower_is_dir: bool,
    committed: bool,
}

impl OverlayTxn {
    pub fn target_path(&self) -> &Path {
        &self.target
    }

    /// Whether the overlay presented an existing entry when preparation began.
    pub fn visible_exists(&self) -> bool {
        self.visible_exists
    }

    /// Commits the overlay mutation after the host filesystem call succeeds.
    pub fn commit(mut self) -> std::io::Result<()> {
        self.committed = true;
        match self.intent {
            Intent::Create | Intent::Modify => {
                if let Some(wh) = self.whiteout.take() {
                    // A directory recreated over a deleted lower directory
                    // becomes opaque before the whiteout goes, so a failure
                    // leaves the lower entries hidden either way.
                    if self.lower_is_dir && self.target.is_dir() {
                        std::fs::write(self.target.join(OPAQUE), b"")?;
                    }
                    match std::fs::remove_file(&wh) {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => return Err(e),
                    }
                }
            }
            Intent::Delete | Intent::RemoveDir => {
                // The whiteout was installed before the host deletion so a
                // failure to create it cannot reveal the underlying entry.
                self.staged_whiteout.take();
            }
            Intent::Read => {}
        }
        Ok(())
    }

    /// Explicitly rolls back any staged copy-up or placeholder without
    /// modifying whiteouts.
    pub fn rollback(mut self) {
        self.rollback_inner();
        self.committed = true;
    }

    fn rollback_inner(&mut self) {
        if let Some(wh) = self.staged_whiteout.take() {
            let _ = std::fs::remove_file(wh);
        }
        if let Some(f) = self.staged_file.take() {
            let _ = std::fs::remove_file(f);
        }
        if let Some(d) = self.staged_dir.take() {
            let _ = std::fs::remove_dir(d);
        }
        for marker in self.cleared_markers.drain(..) {
            let _ = std::fs::write(marker, b"");
        }
    }
}

impl Drop for OverlayTxn {
    fn drop(&mut self) {
        if !self.committed {
            self.rollback_inner();
        }
    }
}

fn stage_delete_placeholder(path: &Path, directory: bool) -> std::io::Result<()> {
    if directory {
        std::fs::create_dir(path)
    } else {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map(drop)
    }
}

fn whiteout_of(p: &Path) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(WHITEOUT);
    PathBuf::from(s)
}

fn is_marker(name: &str) -> bool {
    name.ends_with(WHITEOUT) || name == OPAQUE
}

/// Whether the lower entries at `rel` are hidden by the overlay: an ancestor
/// directory (or, with `include_self`, `rel` itself) was deleted (whiteout)
/// or recreated opaque in the upper layer.
fn lower_hidden(upper_root: &Path, rel: &Path, include_self: bool) -> bool {
    let parts: Vec<_> = rel
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(n) => Some(n),
            _ => None,
        })
        .collect();
    if include_self && upper_root.join(OPAQUE).exists() {
        return true;
    }
    let count = if include_self {
        parts.len()
    } else {
        parts.len().saturating_sub(1)
    };
    let mut acc = PathBuf::new();
    for part in &parts[..count] {
        acc.push(part);
        if join_guest_path(upper_root, &whiteout_of(&acc)).is_file()
            || join_guest_path(upper_root, &acc).join(OPAQUE).exists()
        {
            return true;
        }
    }
    false
}

/// Legacy DOS device names that Win32 maps to devices in any directory.
fn is_dos_device_name(part: &str) -> bool {
    let stem = part
        .split('.')
        .next()
        .unwrap_or(part)
        .trim_end_matches([' ', '.']);
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || (upper.len() == 4
        && (upper.starts_with("COM") || upper.starts_with("LPT"))
        && upper.as_bytes()[3].is_ascii_digit()
        && upper.as_bytes()[3] != b'0')
}

/// Mount containment contract: a guest path resolves inside its mount root.
/// Symbolic links and junctions below the root are followed only while their
/// target stays inside the (canonical) root; anything else is refused. The
/// check covers components that exist when the path is translated; a link
/// swapped in between this check and the host call is not prevented, as the
/// host call is path-based rather than handle-relative.
fn contained(root: &Path, path: &Path) -> bool {
    let Ok(rel) = path.strip_prefix(root) else {
        return false;
    };
    let mut probe = root.to_path_buf();
    let mut deepest_existing = None;
    let mut saw_link = false;
    for part in rel.components() {
        let std::path::Component::Normal(name) = part else {
            continue;
        };
        probe.push(name);
        match std::fs::symlink_metadata(&probe) {
            Ok(meta) => {
                saw_link |= meta.file_type().is_symlink();
                deepest_existing = Some(probe.clone());
            }
            Err(_) => break,
        }
    }
    if !saw_link {
        return true;
    }
    let (Some(existing), Ok(canonical_root)) = (deepest_existing, std::fs::canonicalize(root))
    else {
        return false;
    };
    std::fs::canonicalize(existing).is_ok_and(|target| target.starts_with(&canonical_root))
}

// Never truncate an upper file created by another operation after our lookup.
// Remove a partially copied file if reading or writing fails.
fn copy_up_new(mut source: impl std::io::Read, target: &Path) -> std::io::Result<()> {
    let mut destination = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(target)?;
    if let Err(error) = std::io::copy(&mut source, &mut destination) {
        drop(destination);
        let _ = std::fs::remove_file(target);
        return Err(error);
    }
    Ok(())
}

fn console_drive(path: &str) -> Option<(char, &str)> {
    let path = path
        .strip_prefix(r"\\?\")
        .or_else(|| path.strip_prefix(r"\??\"))
        .unwrap_or(path);
    match path.as_bytes() {
        [letter, b':', ..] if letter.is_ascii_alphabetic() => {
            Some((char::from(letter.to_ascii_uppercase()), &path[2..]))
        }
        _ => None,
    }
}

/// Match existing components on case-sensitive hosts. Prefer an exact match
/// and choose deterministically if two on-disk names differ only in case.
fn join_guest_path(root: &Path, relative: &Path) -> PathBuf {
    #[cfg(windows)]
    return root.join(relative);

    #[cfg(not(windows))]
    {
        let mut path = root.to_owned();
        for part in relative.components() {
            let std::path::Component::Normal(name) = part else {
                continue;
            };
            let exact = path.join(name);
            if std::fs::symlink_metadata(&exact).is_ok() {
                path = exact;
                continue;
            }
            let matched = name.to_str().and_then(|name| {
                std::fs::read_dir(&path)
                    .ok()?
                    .filter_map(Result::ok)
                    .map(|entry| entry.file_name())
                    .filter(|entry| {
                        entry
                            .to_str()
                            .is_some_and(|entry| entry.eq_ignore_ascii_case(name))
                    })
                    .min()
            });
            path = matched.map_or(exact, |name| path.join(name));
        }
        path
    }
}

impl Vfs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mount(&mut self, drive: char, host_root: impl Into<PathBuf>) {
        let drive = drive.to_ascii_uppercase();
        self.overlays.remove(&drive);
        self.mounts.insert(drive, host_root.into());
    }

    /// Makes `drive` copy-on-write over `upper`.
    pub fn overlay(&mut self, drive: char, upper: impl Into<PathBuf>) {
        self.overlays
            .insert(drive.to_ascii_uppercase(), upper.into());
    }

    /// Configures an opt-in read-only `mods/` overlay root (`STRATA_MODS=1`).
    /// Writes and deletes always bypass `mods/`.
    pub fn set_mods_root(&mut self, root: impl Into<PathBuf>) {
        self.mods_root = Some(root.into());
        set_mods_enabled(true);
    }

    /// Resolves a relative path against lexicographically ordered `mods/`
    /// subdirectories (read-only). Links escaping the mods root are ignored.
    /// Single `AtomicBool` fast-path when off.
    pub fn resolve_mod_read(&self, rel: &Path) -> Option<PathBuf> {
        if !mods_enabled() {
            return None;
        }
        if rel
            .components()
            .any(|part| !matches!(part, std::path::Component::Normal(_)))
        {
            return None;
        }
        let mods_root = self.mods_root.as_ref()?;
        let mut subdirs: Vec<PathBuf> = std::fs::read_dir(mods_root)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();
        for dir in subdirs {
            let cand = join_guest_path(&dir, rel);
            if contained(mods_root, &cand) && cand.exists() {
                return Some(cand);
            }
        }
        None
    }

    /// The host path for a console path, given what the call does with it.
    /// On an overlaid drive: reads see the upper copy, then the mounted one
    /// unless whited out; writes copy the file up first; deletes leave a
    /// whiteout (and an empty placeholder for the host call to remove).
    pub fn rewrite_for(&self, console_path: &str, intent: Intent) -> Option<PathBuf> {
        let lower = self.rewrite(console_path)?;
        REWRITES[intent as usize].fetch_add(1, Ordering::Relaxed);
        let (drive, _) = console_drive(console_path)?;
        let Some(upper_root) = self.overlays.get(&drive) else {
            if intent == Intent::Read && mods_enabled() {
                if let Some(root) = self.mounts.get(&drive)
                    && let Ok(rel) = lower.strip_prefix(root)
                    && let Some(mod_path) = self.resolve_mod_read(rel)
                {
                    return Some(mod_path);
                }
            }
            return Some(lower);
        };
        let root = self.mounts.get(&drive)?;
        let rel = lower.strip_prefix(root).ok()?.to_path_buf();
        let upper = join_guest_path(upper_root, &rel);
        if !contained(upper_root, &upper) {
            return None;
        }
        let wh = join_guest_path(upper_root, &whiteout_of(&rel));
        let exists_up = upper.exists();
        let whited = wh.is_file() || lower_hidden(upper_root, &rel, false);
        if intent == Intent::Read && !exists_up && !whited && mods_enabled() {
            if let Some(mod_path) = self.resolve_mod_read(&rel) {
                return Some(mod_path);
            }
        }
        match intent {
            Intent::Read => {
                // A folder only the overlay has (a search pattern in it,
                // or a file under it) is read from the overlay too.
                let only_upper_dir = !lower.exists()
                    && !lower.parent().is_some_and(|p| p.exists())
                    && upper.parent().is_some_and(|p| p.exists());
                Some(if exists_up || whited || only_upper_dir {
                    upper
                } else {
                    lower
                })
            }
            Intent::Modify | Intent::Create => {
                if let Some(parent) = upper.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if intent == Intent::Modify && !exists_up && !whited && lower.is_file() {
                    let _ = std::fs::copy(&lower, &upper);
                }
                let _ = std::fs::remove_file(&wh);
                Some(upper)
            }
            Intent::Delete | Intent::RemoveDir => {
                if !exists_up && !whited && lower.exists() {
                    if let Some(parent) = upper.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    // Something for the host call to remove.
                    let _ = if intent == Intent::Delete {
                        std::fs::write(&upper, b"")
                    } else {
                        std::fs::create_dir_all(&upper)
                    };
                }
                if !whited && lower.exists() {
                    let _ = std::fs::write(&wh, b"");
                }
                Some(upper)
            }
        }
    }

    /// Prepares a `Create` rewrite on an overlaid drive without removing an
    /// existing whiteout until the host create actually succeeds.
    ///
    /// Returns `(target_path, pending_whiteout_to_clear)`. Call
    /// [`Vfs::commit_create`] only after the host create succeeds; if the host
    /// create fails, dropping the whiteout path preserves the whiteout so a
    /// previously deleted lower file is never resurrected.
    pub fn rewrite_for_create_guarded(
        &self,
        console_path: &str,
    ) -> Option<(PathBuf, Option<PathBuf>)> {
        let lower = self.rewrite(console_path)?;
        REWRITES[Intent::Create as usize].fetch_add(1, Ordering::Relaxed);
        let (drive, _) = console_drive(console_path)?;
        let Some(upper_root) = self.overlays.get(&drive) else {
            return Some((lower, None));
        };
        let root = self.mounts.get(&drive)?;
        let rel = lower.strip_prefix(root).ok()?.to_path_buf();
        let upper = join_guest_path(upper_root, &rel);
        if !contained(upper_root, &upper) {
            return None;
        }
        let wh = join_guest_path(upper_root, &whiteout_of(&rel));
        if let Some(parent) = upper.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let pending_wh = wh.exists().then_some(wh);
        Some((upper, pending_wh))
    }

    /// Commits a guarded create by removing the whiteout marker once the host
    /// file creation has succeeded.
    pub fn commit_create(pending_whiteout: Option<PathBuf>) {
        if let Some(wh) = pending_whiteout {
            let _ = std::fs::remove_file(wh);
        }
    }

    /// Prepares a transactional overlay mutation for `console_path`.
    ///
    /// Propagates copy-up, directory, and placeholder creation errors instead of
    /// ignoring them, and defers whiteout creation/removal until
    /// [`OverlayTxn::commit`] is called after the host operation succeeds.
    /// Dropping the returned [`OverlayTxn`] without committing rolls back any
    /// staged copy-up or placeholder.
    pub fn prepare_overlay_mutation(
        &self,
        console_path: &str,
        intent: Intent,
    ) -> std::io::Result<Option<OverlayTxn>> {
        let Some(lower) = self.rewrite(console_path) else {
            if self.is_mounted(console_path) {
                return Err(std::io::Error::from_raw_os_error(ERROR_ACCESS_DENIED));
            }
            return Ok(None);
        };
        REWRITES[intent as usize].fetch_add(1, Ordering::Relaxed);
        let Some((drive, _)) = console_drive(console_path) else {
            return Ok(None);
        };
        let Some(upper_root) = self.overlays.get(&drive) else {
            let visible_exists = lower.exists();
            return Ok(Some(OverlayTxn {
                target: lower,
                intent,
                whiteout: None,
                visible_exists,
                staged_file: None,
                staged_dir: None,
                staged_whiteout: None,
                cleared_markers: Vec::new(),
                lower_is_dir: false,
                committed: false,
            }));
        };
        let denied = || std::io::Error::from_raw_os_error(ERROR_ACCESS_DENIED);
        let Some(root) = self.mounts.get(&drive) else {
            return Err(denied());
        };
        let Ok(rel) = lower.strip_prefix(root) else {
            return Err(denied());
        };
        let upper = join_guest_path(upper_root, rel);
        if !contained(upper_root, &upper) {
            return Err(denied());
        }
        let wh = join_guest_path(upper_root, &whiteout_of(rel));
        let exists_up = upper.exists();
        // An entry under a deleted (or opaque recreated) directory is hidden
        // exactly like one with its own whiteout.
        let whited = wh.is_file() || lower_hidden(upper_root, rel, false);
        let lower_is_dir = lower.is_dir();
        // Whether the lower entry is visible through the overlay.
        let lower_exists = lower.exists() && !whited;

        match intent {
            Intent::Read => {
                let only_upper_dir = !lower.exists()
                    && !lower.parent().is_some_and(|p| p.exists())
                    && upper.parent().is_some_and(|p| p.exists());
                let target = if exists_up || whited || only_upper_dir {
                    upper
                } else {
                    lower
                };
                Ok(Some(OverlayTxn {
                    target,
                    intent,
                    whiteout: None,
                    visible_exists: exists_up || lower_exists,
                    staged_file: None,
                    staged_dir: None,
                    staged_whiteout: None,
                    cleared_markers: Vec::new(),
                    lower_is_dir,
                    committed: true,
                }))
            }
            Intent::Modify | Intent::Create => {
                if let Some(parent) = upper.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let mut staged_file = None;
                if intent == Intent::Modify && !exists_up && lower_exists && lower.is_file() {
                    // Serialize copy-ups so a concurrent preparer never opens
                    // a partially copied upper file; re-check under the lock.
                    static COPY_UP: std::sync::Mutex<()> = std::sync::Mutex::new(());
                    let _copying = COPY_UP.lock().unwrap_or_else(|e| e.into_inner());
                    if !upper.exists() {
                        copy_up_new(std::fs::File::open(&lower)?, &upper)?;
                        staged_file = Some(upper.clone());
                    }
                }
                let own_whiteout = wh.is_file();
                Ok(Some(OverlayTxn {
                    target: upper,
                    intent,
                    whiteout: own_whiteout.then_some(wh),
                    visible_exists: exists_up || lower_exists,
                    staged_file,
                    staged_dir: None,
                    staged_whiteout: None,
                    cleared_markers: Vec::new(),
                    lower_is_dir: own_whiteout && lower_is_dir,
                    committed: false,
                }))
            }
            Intent::Delete | Intent::RemoveDir => {
                let mut staged_file = None;
                let mut staged_dir = None;
                let mut cleared_markers = Vec::new();
                if intent == Intent::RemoveDir && (exists_up || lower_exists) {
                    // Win32 refuses to remove a directory that still lists
                    // entries; through the overlay that is the merged view.
                    let pattern = format!("{}\\*", console_path.trim_end_matches(['\\', '/']));
                    let entries = match self.enumerate_overlay_dir_checked(&pattern) {
                        Some(Ok(entries)) => entries,
                        Some(Err(EnumerateError::PathNotFound)) => {
                            return Err(std::io::Error::from_raw_os_error(3));
                        }
                        Some(Err(EnumerateError::Denied)) | None => return Err(denied()),
                    };
                    if entries.iter().any(|e| e.name != "." && e.name != "..") {
                        return Err(std::io::Error::from_raw_os_error(ERROR_DIR_NOT_EMPTY));
                    }
                    // Markers inside the upper directory would make the host
                    // removal fail; they are restored if it does.
                    if exists_up && upper.is_dir() {
                        let markers: Vec<PathBuf> = std::fs::read_dir(&upper)?
                            .filter_map(Result::ok)
                            .filter(|e| is_marker(&e.file_name().to_string_lossy()))
                            .map(|e| e.path())
                            .collect();
                        for marker in markers {
                            if let Err(e) = std::fs::remove_file(&marker) {
                                for restored in cleared_markers {
                                    let _ = std::fs::write(restored, b"");
                                }
                                return Err(e);
                            }
                            cleared_markers.push(marker);
                        }
                    }
                }
                if !exists_up && lower_exists {
                    if let Some(parent) = upper.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    if intent == Intent::Delete {
                        // Another mutation may have created an upper file
                        // since exists_up was checked. Never truncate it to
                        // make a deletion placeholder.
                        stage_delete_placeholder(&upper, false)?;
                        staged_file = Some(upper.clone());
                    } else {
                        // As with files, fail if another operation created
                        // the target rather than later removing its directory
                        // as though it were our own placeholder.
                        stage_delete_placeholder(&upper, true)?;
                        staged_dir = Some(upper.clone());
                    }
                }
                let mut txn = OverlayTxn {
                    target: upper,
                    intent,
                    whiteout: None,
                    visible_exists: exists_up || lower_exists,
                    staged_file,
                    staged_dir,
                    staged_whiteout: None,
                    cleared_markers,
                    lower_is_dir,
                    committed: false,
                };
                if lower_exists {
                    if let Some(parent) = wh.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    // Never truncate an existing marker or follow a marker
                    // symlink. Failure drops the transaction and its staged
                    // placeholder, leaving the lower entry visible.
                    std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&wh)?;
                    txn.staged_whiteout = Some(wh);
                }
                Ok(Some(txn))
            }
        }
    }

    /// Enumerates a console directory pattern (e.g. `D:\data\*.pak`) across
    /// upper, mods, and lower layers on an overlaid drive, suppressing
    /// `.strata-whiteout` / `.strata-opaque` markers, whited-out lower entries,
    /// lower entries of deleted or opaque directories, and duplicate names
    /// (case-insensitive, upper wins over mods, mods win over lower).
    ///
    /// Returns `None` if `console_pattern` is not on an overlaid drive, and an
    /// empty list if the directory is missing (see
    /// [`Self::enumerate_overlay_dir_checked`] to tell the two apart).
    pub fn enumerate_overlay_dir(&self, console_pattern: &str) -> Option<Vec<MergedDirEntry>> {
        Some(
            self.enumerate_overlay_dir_checked(console_pattern)?
                .unwrap_or_default(),
        )
    }

    /// Like [`Self::enumerate_overlay_dir`], but reports a directory that is
    /// not visible in any layer, or that resolves outside its mount, as an
    /// error. Non-root directories list `.` and `..` first when the pattern
    /// matches them, as `FindFirstFile` does.
    pub fn enumerate_overlay_dir_checked(
        &self,
        console_pattern: &str,
    ) -> Option<Result<Vec<MergedDirEntry>, EnumerateError>> {
        let (drive, _) = console_drive(console_pattern)?;
        let upper_root = self.overlays.get(&drive)?;
        let lower_root = self.mounts.get(&drive)?;

        let normalized = console_pattern.replace('/', "\\");
        let (dir_part, pat_part) = match normalized.rfind('\\') {
            Some(pos) => (&normalized[..=pos], &normalized[pos + 1..]),
            None => (normalized.as_str(), "*"),
        };
        let pat_part = if pat_part.is_empty() { "*" } else { pat_part };
        let Some(lower_dir) = self.rewrite(dir_part) else {
            return Some(Err(EnumerateError::Denied));
        };
        let Ok(rel_dir) = lower_dir.strip_prefix(lower_root) else {
            return Some(Err(EnumerateError::Denied));
        };
        let rel_dir = rel_dir.to_path_buf();
        let upper_dir = join_guest_path(upper_root, &rel_dir);
        if !contained(upper_root, &upper_dir) {
            return Some(Err(EnumerateError::Denied));
        }
        let is_root = rel_dir.as_os_str().is_empty();
        let lower_visible = !lower_hidden(upper_root, &rel_dir, true)
            && (is_root || !join_guest_path(upper_root, &whiteout_of(&rel_dir)).is_file());

        let mut seen = std::collections::HashSet::<String>::new();
        let mut whited_out = std::collections::HashSet::<String>::new();
        let mut entries = Vec::<MergedDirEntry>::new();
        let mut dir_found = upper_dir.is_dir();

        if !is_root {
            for dot in [".", ".."] {
                if wildcard_match_ci(pat_part, dot) {
                    seen.insert(dot.to_string());
                    entries.push(MergedDirEntry {
                        name: dot.to_string(),
                        host_path: upper_dir.clone(),
                        is_dir: true,
                        len: 0,
                    });
                }
            }
        }

        // 1. Upper directory: collect whiteouts, then its own entries.
        match std::fs::read_dir(&upper_dir) {
            Ok(rd) => {
                for entry in rd {
                    let Ok(entry) = entry else {
                        return Some(Err(EnumerateError::Denied));
                    };
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if let Some(stem) = name.strip_suffix(WHITEOUT) {
                        whited_out.insert(fold_case(stem));
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return Some(Err(EnumerateError::Denied)),
        }
        let mut push_layer =
            |root: &Path, dir: &Path, honor_whiteouts: bool, entries: &mut Vec<MergedDirEntry>| {
                let rd = match std::fs::read_dir(dir) {
                    Ok(rd) => rd,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                    Err(_) => return Err(EnumerateError::Denied),
                };
                let mut items: Vec<_> = rd
                    .collect::<std::io::Result<_>>()
                    .map_err(|_| EnumerateError::Denied)?;
                items.sort_by_key(|e| e.file_name());
                for entry in items {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if is_marker(&name) || !wildcard_match_ci(pat_part, &name) {
                        continue;
                    }
                    let key = fold_case(&name);
                    if honor_whiteouts && whited_out.contains(&key) {
                        continue;
                    }
                    if seen.insert(key) {
                        // Metadata follows links. Do not expose targets outside
                        // this layer. Keep the name shadowed, matching lookup of
                        // an inaccessible upper entry.
                        if !contained(root, &entry.path()) {
                            continue;
                        }
                        let meta = entry.metadata().map_err(|_| EnumerateError::Denied)?;
                        entries.push(MergedDirEntry {
                            name,
                            host_path: entry.path(),
                            is_dir: meta.is_dir(),
                            len: meta.len(),
                        });
                    }
                }
                Ok(true)
            };
        if let Err(e) = push_layer(upper_root, &upper_dir, false, &mut entries) {
            return Some(Err(e));
        }

        if lower_visible {
            // 2. Mods directories (if enabled) in lexicographic order.
            if mods_enabled()
                && let Some(mods_root) = &self.mods_root
                && let Ok(rd) = std::fs::read_dir(mods_root)
            {
                let mut subdirs: Vec<PathBuf> = rd
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.is_dir())
                    .collect();
                subdirs.sort();
                for mod_root in subdirs {
                    let mod_dir = join_guest_path(&mod_root, &rel_dir);
                    if contained(mods_root, &mod_dir) {
                        match push_layer(mods_root, &mod_dir, true, &mut entries) {
                            Ok(found) => dir_found |= found,
                            Err(e) => return Some(Err(e)),
                        }
                    }
                }
            }
            // 3. Lower directory, skipping whited-out and shadowed entries.
            match push_layer(lower_root, &lower_dir, true, &mut entries) {
                Ok(found) => dir_found |= found,
                Err(e) => return Some(Err(e)),
            }
        }

        if !dir_found {
            return Some(Err(EnumerateError::PathNotFound));
        }
        Some(Ok(entries))
    }

    pub fn is_empty(&self) -> bool {
        self.mounts.is_empty()
    }

    /// Expose drive letters and overlay status without copying host paths into a report.
    pub fn mounted_drives(&self) -> std::collections::BTreeMap<char, bool> {
        self.mounts
            .keys()
            .map(|&drive| (drive, self.overlays.contains_key(&drive)))
            .collect()
    }

    /// Rewrite a console path like `D:\data\shaders.pak` or `S:/saves/slot0.sav`
    /// to its mounted host path. Paths on unmounted drives pass through unchanged.
    pub fn resolve(&self, console_path: &str) -> PathBuf {
        self.rewrite(console_path)
            .unwrap_or_else(|| Path::new(console_path).to_path_buf())
    }

    /// Whether `console_path` names a drive with a mount. A mutation of such a
    /// path that cannot be translated must fail instead of reaching the host
    /// path of the same name.
    pub fn is_mounted(&self, console_path: &str) -> bool {
        console_drive(console_path).is_some_and(|(drive, _)| self.mounts.contains_key(&drive))
    }

    /// The host path for a path on a mounted drive; `None` for anything else,
    /// including paths that would leave the mount (DOS device names, or a
    /// link resolving outside the root; see [`Vfs::is_mounted`]).
    /// Accepts the Win32 extended-path and NT DOS-drive prefixes.
    pub fn rewrite(&self, console_path: &str) -> Option<PathBuf> {
        let (drive, tail) = console_drive(console_path)?;
        let root = self.mounts.get(&drive)?;
        let mut parts = Vec::new();
        for part in tail.split(['\\', '/']) {
            match part.trim_end_matches(' ') {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                _ if is_dos_device_name(part) => return None,
                _ => parts.push(part),
            }
        }
        if parts.is_empty() {
            return Some(root.clone());
        }
        // The leading relative component prevents a guest drive prefix in
        // the suffix from becoming a host drive prefix when joined.
        let sep = std::path::MAIN_SEPARATOR_STR;
        let path = join_guest_path(root, Path::new(&format!(".{sep}{}", parts.join(sep))));
        if !contained(root, &path) {
            return None;
        }
        #[cfg(windows)]
        {
            let s = path.to_string_lossy();
            if !s.starts_with(r"\\?\") && s.encode_utf16().count() >= 248 {
                let promoted = if let Some(rest) = s.strip_prefix(r"\\") {
                    PathBuf::from(format!(r"\\?\UNC\{rest}"))
                } else {
                    PathBuf::from(format!(r"\\?\{s}"))
                };
                return Some(promoted);
            }
        }
        Some(path)
    }
    /// Mount a GDK package root directory (`G:\` and `D:\`) and the
    /// console's writable drives (`S:\` saves, `T:\` temporary files),
    /// parsing `MicrosoftGame.config` if present. The drives are mounted
    /// with or without a manifest: a title opens `T:\` and `D:\` during
    /// startup and asserts when they are missing.
    pub fn mount_package_dir(&mut self, dir: &Path) -> Option<MicrosoftGameConfig> {
        self.mount('G', dir);
        self.mount('D', dir);
        if crate::envx::var_os("STRATA_NO_OVERLAY").is_none() {
            let upper = overlay_root_for(dir);
            self.overlay('G', &upper);
            self.overlay('D', &upper);
        }
        let scratch = scratch_root_for(dir);
        for (drive, name) in [('S', "saves"), ('T', "temp")] {
            let root = scratch.join(name);
            match std::fs::create_dir_all(&root) {
                Ok(()) => self.mount(drive, &root),
                Err(e) => crate::crash::log_line(&format!(
                    "cannot create {drive}: at {}: {e}",
                    root.display()
                )),
            }
        }
        let cfg_path = dir.join("MicrosoftGame.config");
        let xml = std::fs::read_to_string(cfg_path).ok()?;
        let cfg = parse_microsoft_game_config(&xml);
        crate::gdk_save::configure_pls(cfg.pls_size_mb, cfg.pls_growable_to_mb);
        Some(cfg)
    }
}

/// After a successful move out of `console_path`: the mounted file it came
/// from (if any) is whited out, so the move does not leave a copy behind.
pub fn moved_away(console_path: &str) {
    let Ok(vfs) = global().read() else { return };
    let Some(lower) = vfs.rewrite(console_path) else {
        return;
    };
    let Some((drive, _)) = console_drive(console_path) else {
        return;
    };
    let (Some(upper_root), Some(root)) = (vfs.overlays.get(&drive), vfs.mounts.get(&drive)) else {
        return;
    };
    if let Ok(rel) = lower.strip_prefix(root)
        && lower.exists()
        && !lower_hidden(upper_root, rel, false)
    {
        let _ = std::fs::write(join_guest_path(upper_root, &whiteout_of(rel)), b"");
    }
}

/// The upper folder of a package's overlay: `STRATA_OVERLAY_DIR` or
/// `%LOCALAPPDATA%\Strata\Overlay\<folder name>-<hash of the path>`.
pub fn overlay_root_for(dir: &Path) -> PathBuf {
    let base = crate::envx::var_os("STRATA_OVERLAY_DIR").map_or_else(
        || {
            crate::envx::var_os("LOCALAPPDATA")
                .map_or_else(std::env::temp_dir, PathBuf::from)
                .join("Strata")
                .join("Overlay")
        },
        PathBuf::from,
    );
    base.join(title_data_key(dir))
}

/// The writable per-title folder for `S:` and `T:` without a title data
/// root: `%LOCALAPPDATA%\Strata\Data\<folder name>-<hash of the path>`.
pub fn scratch_root_for(dir: &Path) -> PathBuf {
    crate::envx::var_os("LOCALAPPDATA")
        .map_or_else(std::env::temp_dir, PathBuf::from)
        .join("Strata")
        .join("Data")
        .join(title_data_key(dir))
}

pub(crate) fn title_data_key(dir: &Path) -> String {
    let key = dir.to_string_lossy();
    let key = if cfg!(windows) {
        key.to_ascii_lowercase()
    } else {
        key.into_owned()
    };
    let hash = key.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let name = dir
        .file_name()
        .map_or_else(|| "title".into(), |n| n.to_string_lossy().into_owned());
    format!("{name}-{:08x}", hash as u32)
}

pub fn title_data_dir(root: &Path, executable: &Path) -> std::io::Result<PathBuf> {
    Ok(root.join(title_data_key(&std::fs::canonicalize(executable)?)))
}

/// Parsed fields from an Xbox GDK `MicrosoftGame.config` manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MicrosoftGameConfig {
    pub identity_name: Option<String>,
    pub title_id: Option<String>,
    pub executable_name: Option<String>,
    /// Display title from `<ShellVisuals DefaultDisplayName="...">` for window title.
    pub display_name: Option<String>,
    /// Package-relative icon path from `<ShellVisuals Square150x150Logo/StoreLogo="...">`.
    pub logo_path: Option<String>,
    /// `<PersistentLocalStorage><SizeMB>`: the title's PLS allocation.
    pub pls_size_mb: Option<u64>,
    /// `<PersistentLocalStorage><GrowableToMB>`: the growable PLS limit.
    pub pls_growable_to_mb: Option<u64>,
}

fn extract_xml_attr(xml: &str, tag: &str, attr: &str) -> Option<String> {
    let prefix = format!("<{tag} ");
    let tag_pos = xml.find(&prefix)?;
    let rest = &xml[tag_pos..];
    let end = rest.find('>')?;
    let elem = &rest[..end];
    let needle = format!("{attr}=\"");
    let attr_pos = elem.find(&needle)? + needle.len();
    let val_rest = &elem[attr_pos..];
    let val_end = val_rest.find('"')?;
    Some(val_rest[..val_end].to_string())
}

fn extract_xml_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)?;
    Some(xml[start..start + end].trim().to_string())
}

/// Parse core identity, TitleId, primary executable, and ShellVisuals title/icon
/// from `MicrosoftGame.config`.
pub fn parse_microsoft_game_config(xml: &str) -> MicrosoftGameConfig {
    MicrosoftGameConfig {
        identity_name: extract_xml_attr(xml, "Identity", "Name"),
        title_id: extract_xml_text(xml, "TitleId"),
        executable_name: extract_xml_attr(xml, "Executable", "Name"),
        display_name: extract_xml_attr(xml, "ShellVisuals", "DefaultDisplayName"),
        logo_path: extract_xml_attr(xml, "ShellVisuals", "Square150x150Logo")
            .or_else(|| extract_xml_attr(xml, "ShellVisuals", "StoreLogo"))
            .or_else(|| extract_xml_attr(xml, "ShellVisuals", "Square44x44Logo")),
        pls_size_mb: pls_field(xml, "SizeMB"),
        pls_growable_to_mb: pls_field(xml, "GrowableToMB"),
    }
}

/// A numeric child of the `<PersistentLocalStorage>` element.
fn pls_field(xml: &str, tag: &str) -> Option<u64> {
    let start = xml.find("<PersistentLocalStorage>")?;
    let end = start + xml[start..].find("</PersistentLocalStorage>")?;
    extract_xml_text(&xml[start..end], tag)?.parse().ok()
}

/// Minimal header metadata parsed from an Xbox `.xvc` package container (`"msft-xvd"` magic).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XvcHeader {
    pub version: u32,
    pub content_id: [u8; 16],
    pub encrypted: bool,
}

/// Parse the `"msft-xvd"` / XVC container header (at offset `0x200` in standard XVD/XVC images).
pub fn parse_xvc_header(bytes: &[u8]) -> Option<XvcHeader> {
    let base = if bytes.len() >= 0x240 && &bytes[0x200..0x208] == b"msft-xvd" {
        0x200
    } else if bytes.len() >= 0x40 && &bytes[0..8] == b"msft-xvd" {
        0
    } else {
        return None;
    };
    let version = u32::from_le_bytes(bytes[base + 8..base + 12].try_into().ok()?);
    let flags = u32::from_le_bytes(bytes[base + 12..base + 16].try_into().ok()?);
    let mut content_id = [0u8; 16];
    content_id.copy_from_slice(&bytes[base + 0x10..base + 0x20]);
    Some(XvcHeader {
        version,
        content_id,
        encrypted: (flags & 1) == 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_overlay_keeps_the_package_folder_unchanged() {
        let base = std::env::temp_dir().join(format!("strata-overlay-{}", std::process::id()));
        let (lower, upper) = (base.join("pkg"), base.join("up"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(lower.join("data")).unwrap();
        std::fs::write(lower.join("data/a.bin"), b"original").unwrap();
        const P: &str = "D:/data/a.bin";
        let mut v = Vfs::new();
        v.mount('D', &lower);
        v.overlay('D', &upper);

        // Reads see the package; a modification copies it up first.
        assert_eq!(
            v.rewrite_for(P, Intent::Read).unwrap(),
            lower.join("data").join("a.bin")
        );
        let w = v.rewrite_for(P, Intent::Modify).unwrap();
        assert_eq!(std::fs::read(&w).unwrap(), b"original");
        std::fs::write(&w, b"changed").unwrap();
        let r = v.rewrite_for(P, Intent::Read).unwrap();
        assert_eq!(std::fs::read(r).unwrap(), b"changed");
        assert_eq!(
            std::fs::read(lower.join("data/a.bin")).unwrap(),
            b"original"
        );

        // A delete hides the package file without touching it.
        let d = v.rewrite_for(P, Intent::Delete).unwrap();
        std::fs::remove_file(d).unwrap();
        let r = v.rewrite_for(P, Intent::Read).unwrap();
        assert!(!r.exists(), "deleted through the overlay");
        assert!(lower.join("data/a.bin").exists());

        // Recreating it clears the whiteout.
        let c = v.rewrite_for(P, Intent::Create).unwrap();
        std::fs::write(&c, b"new").unwrap();
        let r = v.rewrite_for(P, Intent::Read).unwrap();
        assert_eq!(std::fs::read(r).unwrap(), b"new");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn rewrites_mounted_console_drives_and_passes_others_through() {
        let data = std::env::temp_dir().join("strata-vfs-test").join("data");
        let saves = std::env::temp_dir().join("strata-vfs-test").join("saves");
        let mut vfs = Vfs::new();
        vfs.mount('d', &data);
        vfs.mount('S', &saves);

        assert_eq!(vfs.resolve(r"D:\shaders.pak"), data.join("shaders.pak"));
        assert_eq!(vfs.resolve("s:/slot0.sav"), saves.join("slot0.sav"));
        assert_eq!(
            vfs.rewrite(r"\\?\D:\a/b.bin"),
            Some(data.join("a").join("b.bin"))
        );
        assert_eq!(
            vfs.rewrite(r"\??\D:\..\./nested/..\file"),
            Some(data.join("file"))
        );
        assert_eq!(vfs.rewrite(r"D:\a\.. \..\file"), Some(data.join("file")));
        assert_eq!(vfs.rewrite("D:"), Some(data.clone()));
        assert_eq!(
            vfs.resolve(r"C:\Windows\System32\kernel32.dll"),
            PathBuf::from(r"C:\Windows\System32\kernel32.dll")
        );
        assert_eq!(vfs.rewrite(r"C:\Windows"), None);
    }

    #[test]
    fn parses_microsoft_game_config_and_xvc_header() {
        let xml = r#"
            <Game configVersion="1">
                <Identity Name="Strata.SampleTitle" Publisher="CN=Strata" Version="1.0.0.0"/>
                <TitleId>1234ABCD</TitleId>
                <ExecutableList>
                    <Executable Name="GameXS.exe" Id="Game"/>
                </ExecutableList>
            </Game>
        "#;
        let cfg = parse_microsoft_game_config(xml);
        assert_eq!(cfg.identity_name.as_deref(), Some("Strata.SampleTitle"));
        assert_eq!(cfg.title_id.as_deref(), Some("1234ABCD"));
        assert_eq!(cfg.executable_name.as_deref(), Some("GameXS.exe"));

        let mut xvc = vec![0u8; 0x240];
        xvc[0x200..0x208].copy_from_slice(b"msft-xvd");
        xvc[0x208..0x20c].copy_from_slice(&3u32.to_le_bytes());
        xvc[0x20c..0x210].copy_from_slice(&1u32.to_le_bytes()); // unencrypted flag
        xvc[0x210..0x220].copy_from_slice(&[0xAB; 16]);
        let hdr = parse_xvc_header(&xvc).expect("valid XVC header");
        assert_eq!(hdr.version, 3);
        assert!(!hdr.encrypted);
        assert_eq!(hdr.content_id, [0xAB; 16]);
    }

    #[test]
    fn case_folding_is_consistent_in_lower_upper_and_whiteout() {
        let base = std::env::temp_dir().join(format!("strata-vfs-case-{}", std::process::id()));
        let (lower, upper) = (base.join("pkg"), base.join("up"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(lower.join("Content")).unwrap();
        std::fs::write(lower.join("Content/Title.BIN"), b"lower").unwrap();
        let mut fs = Vfs::new();
        fs.mount('G', &lower);
        fs.overlay('G', &upper);
        let original = fs
            .rewrite_for(r"\\?\g:\content\title.bin", Intent::Read)
            .unwrap();
        assert_eq!(std::fs::read(original).unwrap(), b"lower");
        let write_path = fs
            .rewrite_for("G:/Content/tItLe.bin", Intent::Modify)
            .unwrap();
        std::fs::write(write_path, b"upper").unwrap();
        let override_path = fs
            .rewrite_for(r"\??\G:\CONTENT\TITLE.BIN", Intent::Read)
            .unwrap();
        assert_eq!(std::fs::read(override_path).unwrap(), b"upper");
        let delete_path = fs
            .rewrite_for("g:/content/title.bin", Intent::Delete)
            .unwrap();
        std::fs::remove_file(delete_path).unwrap();
        assert!(
            !fs.rewrite_for("g:/CONTENT/TITLE.BIN", Intent::Read)
                .unwrap()
                .exists()
        );
        assert_eq!(
            std::fs::read(lower.join("Content/Title.BIN")).unwrap(),
            b"lower"
        );
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn mods_overlay_redirects_reads_and_bypasses_writes() {
        let root =
            std::env::temp_dir().join(format!("strata-vfs-mods-test-{}", std::process::id()));
        let data = root.join("data");
        let mods = root.join("mods");
        let mod_a = mods.join("01_base");
        let mod_b = mods.join("02_override");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&data).unwrap();
        std::fs::create_dir_all(&mod_a).unwrap();
        std::fs::create_dir_all(&mod_b).unwrap();
        std::fs::write(data.join("foo.bin"), b"orig").unwrap();
        std::fs::write(mod_a.join("foo.bin"), b"mod_a").unwrap();
        std::fs::write(mod_b.join("foo.bin"), b"mod_b").unwrap();

        let mut vfs = Vfs::new();
        vfs.mount('D', &data);
        vfs.set_mods_root(&mods);

        assert_eq!(
            vfs.rewrite_for(r"D:\foo.bin", Intent::Read),
            Some(mod_a.join("foo.bin"))
        );
        assert_eq!(
            vfs.rewrite_for(r"D:\foo.bin", Intent::Modify),
            Some(data.join("foo.bin"))
        );
        assert_eq!(
            vfs.rewrite_for(r"D:\foo.bin", Intent::Delete),
            Some(data.join("foo.bin"))
        );
        assert!(vfs.resolve_mod_read(Path::new("../foo.bin")).is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn mods_overlay_does_not_follow_links_outside_mods_root() {
        #[cfg(unix)]
        use std::os::unix::fs::symlink;
        #[cfg(windows)]
        use std::os::windows::fs::symlink_dir as symlink;
        let root = std::env::temp_dir().join(format!(
            "strata-vfs-mod-link-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data = root.join("data");
        let mods = root.join("mods");
        let outside = root.join("outside");
        let upper = root.join("upper");
        for path in [&data, &mods, &outside, &upper] {
            std::fs::create_dir_all(path).unwrap();
        }
        std::fs::write(outside.join("secret.bin"), b"secret").unwrap();
        if let Err(error) = symlink(&outside, mods.join("01_escape")) {
            std::fs::remove_dir_all(root).unwrap();
            // Creating symlinks on Windows may require developer mode or privilege.
            #[cfg(windows)]
            if error.raw_os_error() == Some(1314)
                || error.kind() == std::io::ErrorKind::PermissionDenied
            {
                eprintln!("skipping symlink test: {error}");
                return;
            }
            panic!("could not create test symlink: {error}");
        }
        let mut vfs = Vfs::new();
        vfs.mount('D', &data);
        vfs.overlay('D', &upper);
        vfs.set_mods_root(&mods);
        assert_eq!(
            vfs.rewrite_for(r"D:\secret.bin", Intent::Read),
            Some(data.join("secret.bin"))
        );
        let entries = vfs.enumerate_overlay_dir(r"D:\*").unwrap();
        assert!(!entries.iter().any(|entry| entry.name == "secret.bin"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn enumeration_does_not_expose_escaping_link() {
        #[cfg(unix)]
        use std::os::unix::fs::symlink;
        #[cfg(windows)]
        use std::os::windows::fs::symlink_file as symlink;
        let root = std::env::temp_dir().join(format!(
            "strata-vfs-enumeration-link-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let lower = root.join("lower");
        let upper = root.join("upper");
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("file.bin"), b"safe").unwrap();
        std::fs::write(root.join("outside.bin"), b"secret outside").unwrap();
        if let Err(error) = symlink(root.join("outside.bin"), upper.join("file.bin")) {
            std::fs::remove_dir_all(root).unwrap();
            #[cfg(windows)]
            if error.raw_os_error() == Some(1314)
                || error.kind() == std::io::ErrorKind::PermissionDenied
            {
                eprintln!("skipping symlink test: {error}");
                return;
            }
            panic!("could not create test symlink: {error}");
        }
        let mut vfs = Vfs::new();
        vfs.mount('D', &lower);
        vfs.overlay('D', &upper);
        let entries = vfs.enumerate_overlay_dir(r"D:\*").unwrap();
        assert!(!entries.iter().any(|entry| entry.name == "file.bin"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn enumeration_errors_do_not_allow_directory_removal() {
        let dir = std::env::temp_dir().join(format!(
            "strata-enumerate-error-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let lower = dir.join("lower");
        let upper = dir.join("upper");
        std::fs::create_dir_all(lower.join("folder")).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("folder/child"), b"keep").unwrap();
        // An upper file shadows the lower directory and cannot be enumerated.
        std::fs::write(upper.join("folder"), b"upper").unwrap();
        let mut v = Vfs::new();
        v.mount('D', &lower);
        v.overlay('D', &upper);
        assert!(matches!(
            v.enumerate_overlay_dir_checked(r"D:\folder\*"),
            Some(Err(EnumerateError::Denied))
        ));
        assert!(
            v.prepare_overlay_mutation(r"D:\folder", Intent::RemoveDir)
                .is_err()
        );
        assert_eq!(std::fs::read(upper.join("folder")).unwrap(), b"upper");
        assert!(lower.join("folder/child").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn delete_placeholders_do_not_overwrite_concurrent_entries() {
        let dir = std::env::temp_dir().join(format!(
            "strata-delete-stage-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let file = dir.join("save");
        std::fs::write(&file, b"concurrent write").unwrap();
        assert_eq!(
            stage_delete_placeholder(&file, false).unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(&file).unwrap(), b"concurrent write");
        let subdir = dir.join("folder");
        std::fs::create_dir(&subdir).unwrap();
        assert_eq!(
            stage_delete_placeholder(&subdir, true).unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert!(subdir.is_dir());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn copy_up_does_not_overwrite_existing_upper_file() {
        let dir = std::env::temp_dir().join(format!(
            "strata-copy-up-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("save");
        std::fs::write(&path, b"upper").unwrap();
        assert_eq!(
            copy_up_new(&b"lower"[..], &path).unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"upper");
        std::fs::remove_file(&path).unwrap();
        struct Broken;
        impl std::io::Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("injected failure"))
            }
        }
        assert!(copy_up_new(Broken, &path).is_err());
        assert!(!path.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_create_preserves_whiteout_on_overlaid_drive() {
        let root =
            std::env::temp_dir().join(format!("strata-vfs-wh-preserve-{}", std::process::id()));
        let lower = root.join("lower");
        let upper = root.join("upper");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("slot.sav"), b"lower-data").unwrap();

        let mut vfs = Vfs::new();
        vfs.mount('D', &lower);
        vfs.overlay('D', &upper);

        // Delete the file -> creates a whiteout in upper.
        let del_path = vfs.rewrite_for(r"D:\slot.sav", Intent::Delete).unwrap();
        let _ = std::fs::remove_file(&del_path);

        // Start a guarded create, then simulate host create failure (do NOT call commit_create).
        let (target, pending_wh) = vfs.rewrite_for_create_guarded(r"D:\slot.sav").unwrap();
        assert!(pending_wh.is_some());
        assert_eq!(target, upper.join("slot.sav"));
        // Whiteout must still exist so a Read does NOT resurrect lower-data.
        assert_eq!(
            vfs.rewrite_for(r"D:\slot.sav", Intent::Read),
            Some(upper.join("slot.sav"))
        );

        // Once host create succeeds and commit_create is called, whiteout is removed.
        std::fs::write(&target, b"new-data").unwrap();
        Vfs::commit_create(pending_wh);
        assert!(!whiteout_of(&upper.join("slot.sav")).exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn overlay_txn_rolls_back_failed_delete_and_commits_on_success() {
        let root = std::env::temp_dir().join(format!("strata-vfs-txn-{}", std::process::id()));
        let lower = root.join("lower");
        let upper = root.join("upper");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("keep.sav"), b"lower-bytes").unwrap();

        let mut vfs = Vfs::new();
        vfs.mount('D', &lower);
        vfs.overlay('D', &upper);

        // Simulate access-denied delete: prepare then drop without commit.
        {
            let txn = vfs
                .prepare_overlay_mutation(r"D:\keep.sav", Intent::Delete)
                .unwrap()
                .unwrap();
            assert!(txn.target_path().exists());
            assert!(whiteout_of(&upper.join("keep.sav")).is_file());
            // Do NOT commit -> rollback removes both placeholder and whiteout.
        }
        assert!(!upper.join("keep.sav").exists());
        assert!(!whiteout_of(&upper.join("keep.sav")).exists());
        assert_eq!(
            vfs.rewrite_for(r"D:\keep.sav", Intent::Read),
            Some(lower.join("keep.sav"))
        );

        // Now perform a successful delete + commit -> whiteout is written.
        let txn = vfs
            .prepare_overlay_mutation(r"D:\keep.sav", Intent::Delete)
            .unwrap()
            .unwrap();
        std::fs::remove_file(txn.target_path()).unwrap();
        txn.commit().unwrap();
        assert!(whiteout_of(&upper.join("keep.sav")).exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn failed_whiteout_creation_aborts_delete_without_losing_lower_file() {
        let root = std::env::temp_dir().join(format!(
            "strata-vfs-whiteout-failure-{}",
            std::process::id()
        ));
        let lower = root.join("lower");
        let upper = root.join("upper");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("keep.sav"), b"lower-bytes").unwrap();
        // A directory at the marker path makes create_new fail on all hosts.
        std::fs::create_dir(whiteout_of(&upper.join("keep.sav"))).unwrap();
        let mut vfs = Vfs::new();
        vfs.mount('D', &lower);
        vfs.overlay('D', &upper);

        assert!(
            vfs.prepare_overlay_mutation(r"D:\keep.sav", Intent::Delete)
                .is_err()
        );
        assert!(!upper.join("keep.sav").exists());
        assert_eq!(
            std::fs::read(lower.join("keep.sav")).unwrap(),
            b"lower-bytes"
        );
        assert_eq!(
            vfs.rewrite_for(r"D:\keep.sav", Intent::Read),
            Some(lower.join("keep.sav"))
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn enumerate_overlay_dir_merges_and_suppresses_whiteouts() {
        let root = std::env::temp_dir().join(format!("strata-vfs-enum-{}", std::process::id()));
        let lower = root.join("lower");
        let upper = root.join("upper");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("a.pak"), b"lower-a").unwrap();
        std::fs::write(lower.join("b.pak"), b"lower-b").unwrap();
        std::fs::write(lower.join("gone.pak"), b"lower-gone").unwrap();
        std::fs::write(upper.join("b.pak"), b"upper-b-override").unwrap();
        std::fs::write(upper.join("c.pak"), b"upper-c").unwrap();
        std::fs::write(whiteout_of(&upper.join("gone.pak")), b"").unwrap();

        let mut vfs = Vfs::new();
        vfs.mount('D', &lower);
        vfs.overlay('D', &upper);

        let entries = vfs.enumerate_overlay_dir(r"D:\*.pak").unwrap();
        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        assert!(names.contains(&"a.pak"));
        assert!(names.contains(&"b.pak"));
        assert!(names.contains(&"c.pak"));
        assert!(!names.contains(&"gone.pak"));
        assert_eq!(names.len(), 3);
        let b_entry = entries.iter().find(|e| e.name == "b.pak").unwrap();
        assert_eq!(b_entry.host_path, upper.join("b.pak"));

        let _ = std::fs::remove_dir_all(&root);
    }

    fn scratch(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base =
            std::env::temp_dir().join(format!("strata-vfs-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(base.join("lower")).unwrap();
        std::fs::create_dir_all(base.join("upper")).unwrap();
        base
    }

    fn overlaid(base: &Path) -> Vfs {
        let mut v = Vfs::new();
        v.mount('D', base.join("lower"));
        v.overlay('D', base.join("upper"));
        v
    }

    #[test]
    fn wildcards_follow_find_first_file_conventions() {
        assert!(wildcard_match_ci("*.*", "README"));
        assert!(wildcard_match_ci("*.", "README"));
        assert!(!wildcard_match_ci("*.", "a.txt"));
        assert!(wildcard_match_ci("*.PAK", "data.pak"));
        assert!(wildcard_match_ci("SAVE?.BIN", "save1.bin"));
        assert!(wildcard_match_ci("ÄB*", "äbc"));
        assert!(!wildcard_match_ci("a?", "a"));
    }

    #[test]
    fn rewrite_refuses_device_names_and_reports_mounted_drives() {
        let base = scratch("dev");
        let v = overlaid(&base);
        assert!(v.rewrite(r"D:\NUL").is_none());
        assert!(v.rewrite(r"D:\dir\com1.txt").is_none());
        assert!(v.rewrite(r"D:\dir\console.txt").is_some());
        assert!(
            v.rewrite(r"D:\..\..\..\escape")
                .unwrap()
                .starts_with(base.join("lower"))
        );
        assert!(v.is_mounted(r"d:\anything"));
        assert!(!v.is_mounted(r"C:\Windows"));
        // A mutation of an untranslatable mounted path fails closed.
        let err = v
            .prepare_overlay_mutation(r"D:\CON", Intent::Create)
            .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(ERROR_ACCESS_DENIED));
        let _ = std::fs::remove_dir_all(base);
    }

    #[cfg(windows)]
    fn junction(link: &Path, target: &Path) -> bool {
        std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .is_ok_and(|o| o.status.success())
    }

    #[cfg(windows)]
    #[test]
    fn links_are_followed_only_inside_the_mount() {
        let base = scratch("link");
        let outside = base.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.bin"), b"host").unwrap();
        std::fs::create_dir_all(base.join("lower/real")).unwrap();
        std::fs::write(base.join("lower/real/ok.bin"), b"ok").unwrap();
        if !junction(&base.join("lower").join("escape"), &outside)
            || !junction(
                &base.join("lower").join("inner"),
                &base.join("lower").join("real"),
            )
        {
            eprintln!("junctions unavailable; skipping");
            let _ = std::fs::remove_dir_all(base);
            return;
        }
        let v = overlaid(&base);
        assert!(v.rewrite(r"D:\escape\secret.bin").is_none());
        assert!(
            v.rewrite_for(r"D:\escape\secret.bin", Intent::Read)
                .is_none()
        );
        assert_eq!(
            v.prepare_overlay_mutation(r"D:\escape\secret.bin", Intent::Delete)
                .unwrap_err()
                .raw_os_error(),
            Some(ERROR_ACCESS_DENIED)
        );
        assert_eq!(
            v.enumerate_overlay_dir_checked(r"D:\escape\*"),
            Some(Err(EnumerateError::Denied))
        );
        let inner = v.rewrite_for(r"D:\inner\ok.bin", Intent::Read).unwrap();
        assert_eq!(std::fs::read(inner).unwrap(), b"ok");
        // An upper-layer junction is refused too.
        assert!(junction(&base.join("upper").join("up"), &outside));
        assert!(v.rewrite_for(r"D:\up\secret.bin", Intent::Create).is_none());
        assert_eq!(std::fs::read(outside.join("secret.bin")).unwrap(), b"host");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn deleted_directories_hide_lower_children_and_recreate_opaque() {
        let base = scratch("rmdir");
        let (lower, upper) = (base.join("lower"), base.join("upper"));
        std::fs::create_dir_all(lower.join("dir")).unwrap();
        std::fs::write(lower.join("dir/a.bin"), b"a").unwrap();
        let v = overlaid(&base);

        // Not empty in the merged view: refused before touching anything.
        let err = v
            .prepare_overlay_mutation(r"D:\dir", Intent::RemoveDir)
            .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(ERROR_DIR_NOT_EMPTY));

        // Delete the only child, then the directory (its whiteout marker is
        // cleared for the host call and the directory whited out).
        let txn = v
            .prepare_overlay_mutation(r"D:\dir\a.bin", Intent::Delete)
            .unwrap()
            .unwrap();
        std::fs::remove_file(txn.target_path()).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            v.enumerate_overlay_dir(r"D:\dir\*").unwrap().len(),
            2,
            ". and .."
        );

        // A failed removal restores the cleared marker.
        let txn = v
            .prepare_overlay_mutation(r"D:\dir", Intent::RemoveDir)
            .unwrap()
            .unwrap();
        assert!(!upper.join("dir/a.bin.strata-whiteout").exists());
        drop(txn);
        assert!(upper.join("dir/a.bin.strata-whiteout").exists());

        let txn = v
            .prepare_overlay_mutation(r"D:\dir", Intent::RemoveDir)
            .unwrap()
            .unwrap();
        std::fs::remove_dir(txn.target_path()).unwrap();
        txn.commit().unwrap();
        assert!(
            !v.rewrite_for(r"D:\dir\a.bin", Intent::Read)
                .unwrap()
                .exists()
        );
        assert_eq!(
            v.enumerate_overlay_dir_checked(r"D:\dir\*"),
            Some(Err(EnumerateError::PathNotFound))
        );
        assert!(
            !v.enumerate_overlay_dir(r"D:\*")
                .unwrap()
                .iter()
                .any(|e| e.name == "dir")
        );

        // Recreating the directory keeps the lower children hidden.
        let txn = v
            .prepare_overlay_mutation(r"D:\dir", Intent::Create)
            .unwrap()
            .unwrap();
        std::fs::create_dir(txn.target_path()).unwrap();
        txn.commit().unwrap();
        assert!(upper.join("dir").join(OPAQUE).exists());
        let names: Vec<String> = v
            .enumerate_overlay_dir(r"D:\dir\*.*")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, [".", ".."]);
        assert!(
            !v.rewrite_for(r"D:\dir\a.bin", Intent::Read)
                .unwrap()
                .exists()
        );
        assert_eq!(std::fs::read(lower.join("dir/a.bin")).unwrap(), b"a");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn failed_host_create_keeps_whiteout_and_copy_up_rolls_back() {
        let base = scratch("create");
        let (lower, upper) = (base.join("lower"), base.join("upper"));
        std::fs::write(lower.join("gone.bin"), b"lower").unwrap();
        std::fs::write(lower.join("edit.bin"), b"lower").unwrap();
        std::fs::write(upper.join("gone.bin.strata-whiteout"), b"").unwrap();
        let v = overlaid(&base);
        for intent in [Intent::Create, Intent::Modify] {
            let txn = v
                .prepare_overlay_mutation(r"D:\gone.bin", intent)
                .unwrap()
                .unwrap();
            assert!(!txn.visible_exists());
            drop(txn); // host call failed
            assert!(upper.join("gone.bin.strata-whiteout").exists());
            assert!(!upper.join("gone.bin").exists());
        }
        let txn = v
            .prepare_overlay_mutation(r"D:\edit.bin", Intent::Modify)
            .unwrap()
            .unwrap();
        assert_eq!(std::fs::read(txn.target_path()).unwrap(), b"lower");
        txn.rollback();
        assert!(!upper.join("edit.bin").exists());
        assert_eq!(
            v.rewrite_for(r"D:\edit.bin", Intent::Read).unwrap(),
            lower.join("edit.bin")
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn concurrent_modify_copy_up_never_clobbers_upper_data() {
        let base = scratch("race");
        std::fs::write(base.join("lower/slot.sav"), vec![7u8; 1 << 16]).unwrap();
        let v = std::sync::Arc::new(overlaid(&base));
        let threads: Vec<_> = (0..8)
            .map(|i| {
                let v = std::sync::Arc::clone(&v);
                std::thread::spawn(move || {
                    match v.prepare_overlay_mutation(r"D:\slot.sav", Intent::Modify) {
                        Ok(Some(txn)) => {
                            txn.commit().unwrap();
                            true
                        }
                        Ok(None) => unreachable!(),
                        Err(e) => {
                            assert_eq!(
                                e.kind(),
                                std::io::ErrorKind::AlreadyExists,
                                "thread {i}: {e}"
                            );
                            false
                        }
                    }
                })
            })
            .collect();
        let winners = threads
            .into_iter()
            .map(|t| t.join().unwrap())
            .filter(|&w| w)
            .count();
        assert!(winners >= 1);
        assert_eq!(
            std::fs::read(base.join("upper/slot.sav")).unwrap(),
            vec![7u8; 1 << 16]
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn parses_persistent_local_storage_sizes() {
        let xml = r#"<Game><PersistentLocalStorage><SizeMB>1024</SizeMB><GrowableToMB>4096</GrowableToMB></PersistentLocalStorage></Game>"#;
        let cfg = parse_microsoft_game_config(xml);
        assert_eq!(
            (cfg.pls_size_mb, cfg.pls_growable_to_mb),
            (Some(1024), Some(4096))
        );
        let none = parse_microsoft_game_config("<Game><SizeMB>5</SizeMB></Game>");
        assert_eq!((none.pls_size_mb, none.pls_growable_to_mb), (None, None));
    }

    #[test]
    fn rewrite_never_escapes_mount_root_via_dotdot() {
        let root = std::env::temp_dir().join(format!("strata-vfs-trav-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut vfs = Vfs::default();
        vfs.mount('G', &root);
        for guest in [
            r"G:\..\..\Windows\system32",
            r"G:/../outside.txt",
            r"G:\a\..\..\..\b",
        ] {
            let host = vfs.rewrite(guest).expect("clamped inside mount");
            assert!(host.starts_with(&root), "{guest} -> {}", host.display());
        }
        assert!(vfs.rewrite(r"G:\CON").is_none());
        assert!(vfs.rewrite(r"Z:\unmounted").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }
}
