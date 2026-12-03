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

/// A merged directory entry returned by [`Vfs::enumerate_overlay_dir`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergedDirEntry {
    pub name: String,
    pub host_path: PathBuf,
    pub is_dir: bool,
    pub len: u64,
}

/// Case-insensitive Win32-style wildcard matcher (`*` and `?`).
pub(crate) fn wildcard_match_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().map(|c| c.to_ascii_lowercase()).collect();
    let t: Vec<char> = text.chars().map(|c| c.to_ascii_lowercase()).collect();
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

/// Staged overlay mutation that commits whiteout changes only on
/// [`OverlayTxn::commit`] and rolls back staged files/directories on drop.
#[derive(Debug)]
pub struct OverlayTxn {
    target: PathBuf,
    intent: Intent,
    whiteout: Option<PathBuf>,
    lower_exists: bool,
    visible_exists: bool,
    staged_file: Option<PathBuf>,
    staged_dir: Option<PathBuf>,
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
                    match std::fs::remove_file(&wh) {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => return Err(e),
                    }
                }
            }
            Intent::Delete | Intent::RemoveDir => {
                if self.lower_exists
                    && let Some(wh) = self.whiteout.take()
                {
                    if let Some(parent) = wh.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(&wh, b"")?;
                }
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
        if let Some(f) = self.staged_file.take() {
            let _ = std::fs::remove_file(f);
        }
        if let Some(d) = self.staged_dir.take() {
            let _ = std::fs::remove_dir(d);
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

fn whiteout_of(p: &Path) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(WHITEOUT);
    PathBuf::from(s)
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
    /// subdirectories (read-only). Single `AtomicBool` fast-path when off.
    pub fn resolve_mod_read(&self, rel: &Path) -> Option<PathBuf> {
        if !mods_enabled() {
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
            if cand.exists() {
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
        let wh = join_guest_path(upper_root, &whiteout_of(&rel));
        let exists_up = upper.exists();
        if intent == Intent::Read && !exists_up && !wh.exists() && mods_enabled() {
            if let Some(mod_path) = self.resolve_mod_read(&rel) {
                return Some(mod_path);
            }
        }
        let whited = wh.exists();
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
                if lower.exists() {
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
                lower_exists: false,
                visible_exists,
                staged_file: None,
                staged_dir: None,
                committed: false,
            }));
        };
        let Some(root) = self.mounts.get(&drive) else {
            return Ok(None);
        };
        let Ok(rel) = lower.strip_prefix(root) else {
            return Ok(None);
        };
        let upper = join_guest_path(upper_root, rel);
        let wh = join_guest_path(upper_root, &whiteout_of(rel));
        let exists_up = upper.exists();
        let whited = wh.exists();
        let lower_exists = lower.exists();

        match intent {
            Intent::Read => {
                let only_upper_dir = !lower_exists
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
                    lower_exists,
                    visible_exists: exists_up || (lower_exists && !whited),
                    staged_file: None,
                    staged_dir: None,
                    committed: true,
                }))
            }
            Intent::Modify | Intent::Create => {
                if let Some(parent) = upper.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let mut staged_file = None;
                if intent == Intent::Modify && !exists_up && !whited && lower.is_file() {
                    std::fs::copy(&lower, &upper)?;
                    staged_file = Some(upper.clone());
                }
                Ok(Some(OverlayTxn {
                    target: upper,
                    intent,
                    whiteout: whited.then_some(wh),
                    lower_exists,
                    visible_exists: exists_up || (lower_exists && !whited),
                    staged_file,
                    staged_dir: None,
                    committed: false,
                }))
            }
            Intent::Delete | Intent::RemoveDir => {
                let mut staged_file = None;
                let mut staged_dir = None;
                if !exists_up && !whited && lower_exists {
                    if let Some(parent) = upper.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    if intent == Intent::Delete {
                        std::fs::write(&upper, b"")?;
                        staged_file = Some(upper.clone());
                    } else {
                        std::fs::create_dir_all(&upper)?;
                        staged_dir = Some(upper.clone());
                    }
                }
                Ok(Some(OverlayTxn {
                    target: upper,
                    intent,
                    whiteout: lower_exists.then_some(wh),
                    lower_exists,
                    visible_exists: exists_up || (lower_exists && !whited),
                    staged_file,
                    staged_dir,
                    committed: false,
                }))
            }
        }
    }

    /// Enumerates a console directory pattern (e.g. `D:\data\*.pak`) across
    /// upper, mods, and lower layers on an overlaid drive, suppressing
    /// `.strata-whiteout` markers, whited-out lower entries, and duplicate names
    /// (case-insensitive, upper wins over mods, mods win over lower).
    ///
    /// Returns `None` if `console_pattern` is not on an overlaid drive.
    pub fn enumerate_overlay_dir(&self, console_pattern: &str) -> Option<Vec<MergedDirEntry>> {
        let (drive, _) = console_drive(console_pattern)?;
        let upper_root = self.overlays.get(&drive)?;
        let lower_root = self.mounts.get(&drive)?;

        let normalized = console_pattern.replace('/', "\\");
        let (dir_part, pat_part) = match normalized.rfind('\\') {
            Some(pos) => (&normalized[..=pos], &normalized[pos + 1..]),
            None => (normalized.as_str(), "*"),
        };
        let lower_dir = self.rewrite(dir_part)?;
        let rel_dir = lower_dir.strip_prefix(lower_root).ok()?.to_path_buf();
        let upper_dir = join_guest_path(upper_root, &rel_dir);

        let mut seen = std::collections::HashSet::<String>::new();
        let mut whited_out = std::collections::HashSet::<String>::new();
        let mut entries = Vec::<MergedDirEntry>::new();

        // 1. Scan upper directory first: collect whiteouts and upper entries.
        if let Ok(rd) = std::fs::read_dir(&upper_dir) {
            let mut upper_items: Vec<_> = rd.filter_map(Result::ok).collect();
            upper_items.sort_by_key(|e| e.file_name());
            for entry in &upper_items {
                let name = entry.file_name().to_string_lossy().into_owned();
                if let Some(stem) = name.strip_suffix(WHITEOUT) {
                    whited_out.insert(stem.to_ascii_lowercase());
                }
            }
            for entry in upper_items {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.ends_with(WHITEOUT) {
                    continue;
                }
                if !wildcard_match_ci(pat_part, &name) {
                    continue;
                }
                let key = name.to_ascii_lowercase();
                if seen.insert(key)
                    && let Ok(meta) = entry.metadata()
                {
                    entries.push(MergedDirEntry {
                        name,
                        host_path: entry.path(),
                        is_dir: meta.is_dir(),
                        len: meta.len(),
                    });
                }
            }
        }

        // 2. Scan mods directories (if enabled) in lexicographic order.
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
                if let Ok(mrd) = std::fs::read_dir(&mod_dir) {
                    let mut mod_items: Vec<_> = mrd.filter_map(Result::ok).collect();
                    mod_items.sort_by_key(|e| e.file_name());
                    for entry in mod_items {
                        let name = entry.file_name().to_string_lossy().into_owned();
                        if name.ends_with(WHITEOUT) || !wildcard_match_ci(pat_part, &name) {
                            continue;
                        }
                        let key = name.to_ascii_lowercase();
                        if !whited_out.contains(&key)
                            && seen.insert(key)
                            && let Ok(meta) = entry.metadata()
                        {
                            entries.push(MergedDirEntry {
                                name,
                                host_path: entry.path(),
                                is_dir: meta.is_dir(),
                                len: meta.len(),
                            });
                        }
                    }
                }
            }
        }

        // 3. Scan lower directory, skipping whited-out and shadowed entries.
        if let Ok(rd) = std::fs::read_dir(&lower_dir) {
            let mut lower_items: Vec<_> = rd.filter_map(Result::ok).collect();
            lower_items.sort_by_key(|e| e.file_name());
            for entry in lower_items {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.ends_with(WHITEOUT) || !wildcard_match_ci(pat_part, &name) {
                    continue;
                }
                let key = name.to_ascii_lowercase();
                if !whited_out.contains(&key)
                    && seen.insert(key)
                    && let Ok(meta) = entry.metadata()
                {
                    entries.push(MergedDirEntry {
                        name,
                        host_path: entry.path(),
                        is_dir: meta.is_dir(),
                        len: meta.len(),
                    });
                }
            }
        }

        Some(entries)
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

    /// The host path for a path on a mounted drive; `None` for anything else.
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
                _ => parts.push(part),
            }
        }
        if parts.is_empty() {
            return Some(root.clone());
        }
        // The leading relative component prevents a guest drive prefix in
        // the suffix from becoming a host drive prefix when joined.
        let sep = std::path::MAIN_SEPARATOR_STR;
        Some(join_guest_path(
            root,
            Path::new(&format!(".{sep}{}", parts.join(sep))),
        ))
    }
    /// Mount a GDK package root directory (`G:\` and `D:\`), parsing
    /// `MicrosoftGame.config` if present.
    pub fn mount_package_dir(&mut self, dir: &Path) -> Option<MicrosoftGameConfig> {
        self.mount('G', dir);
        self.mount('D', dir);
        if std::env::var_os("STRATA_NO_OVERLAY").is_none() {
            let upper = overlay_root_for(dir);
            self.overlay('G', &upper);
            self.overlay('D', &upper);
        }
        let cfg_path = dir.join("MicrosoftGame.config");
        let xml = std::fs::read_to_string(cfg_path).ok()?;
        Some(parse_microsoft_game_config(&xml))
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
    {
        let _ = std::fs::write(join_guest_path(upper_root, &whiteout_of(rel)), b"");
    }
}

/// The upper folder of a package's overlay: `STRATA_OVERLAY_DIR` or
/// `%LOCALAPPDATA%\Strata\Overlay\<folder name>-<hash of the path>`.
pub fn overlay_root_for(dir: &Path) -> PathBuf {
    let base = std::env::var_os("STRATA_OVERLAY_DIR").map_or_else(
        || {
            std::env::var_os("LOCALAPPDATA")
                .map_or_else(std::env::temp_dir, PathBuf::from)
                .join("Strata")
                .join("Overlay")
        },
        PathBuf::from,
    );
    base.join(title_data_key(dir))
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
    }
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

        let _ = std::fs::remove_dir_all(&root);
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
            // Do NOT commit -> rollback removes placeholder and never writes whiteout.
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
}
