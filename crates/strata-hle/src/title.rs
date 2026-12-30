//! A title session: the executable, the DLLs it ships beside it, and the
//! hooks that make the process look like the title's own.
//!
//! Import resolution, for every `dll!function`, in order:
//!
//! 1. a Strata override of a host export ([`import_override`]): library
//!    loading, threads, process exit and path-taking file calls;
//! 2. a Strata HLE module (`xmem.dll`, `d3d12_xs.dll`, ...); `kernelx.dll`
//!    falls back to the host's kernel exports;
//! 3. the host's own export, for host DLLs;
//! 4. an export of a DLL the title ships beside its executable (only DLLs
//!    neither of the above serves), mapped like the executable;
//! 5. a named stub ([`crate::stubs`]).
//!
//! `LoadLibrary*` of a console DLL returns a pseudo handle whose
//! `GetProcAddress` finds our functions; of a title DLL, its mapped image
//! (mapping and attaching it first). `GetModuleHandle(NULL)` and
//! `GetModuleFileName(NULL)` answer for the title, not for Strata.
//! Every thread in the process, the title's or the host's, tells every
//! attached title module of its start and end (`DLL_THREAD_ATTACH` /
//! `DETACH`): the Windows loader calls each image's entry thunk, which
//! forwards to its TLS callbacks and `DllMain`. Threads the title starts
//! through `CreateThread`/`_beginthread(ex)` cover images without a thunk.

#[cfg(not(windows))]
use crate::no_windows::{
    CloseHandle, CreateThread, ExitThread, GetCurrentThreadId, GetExitCodeThread, OsStrExt as _,
    ResumeThread, SetLastError, TerminateThread, WaitForSingleObject,
};
use std::ffi::{CStr, c_void};
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::ThreadId;

use crate::loader::{
    DLL_THREAD_ATTACH, DLL_THREAD_DETACH, ImportResolver, MapError, MappedImage, Resolution,
};
use crate::pe::{ExportFunc, Pe64Info};
use crate::runtime::{DllClass, classify_dll};
use crate::stubs::UnimplementedPolicy;

type Handle = *mut c_void;
type ThreadProc = unsafe extern "win64" fn(*mut c_void) -> u32;
type VoidThreadProc = unsafe extern "C" fn(*mut c_void);

#[cfg(windows)]
unsafe extern "system" {
    fn CreateThread(
        sa: *mut c_void,
        stack: usize,
        start: ThreadProc,
        param: *mut c_void,
        flags: u32,
        tid: *mut u32,
    ) -> Handle;
    fn ResumeThread(handle: Handle) -> u32;
    fn WaitForSingleObject(handle: Handle, ms: u32) -> u32;
    fn GetExitCodeThread(handle: Handle, code: *mut u32) -> i32;
    fn CloseHandle(handle: Handle) -> i32;
    fn ExitThread(code: u32) -> !;
    fn GetCurrentThreadId() -> u32;
    fn TerminateThread(handle: Handle, code: u32) -> i32;
    fn SetLastError(code: u32);
}

#[cfg(test)]
const INFINITE: u32 = u32::MAX;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_PROC_NOT_FOUND: u32 = 127;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_DLL_INIT_FAILED: u32 = 1114;
const ERROR_SHUTDOWN_IN_PROGRESS: u32 = 1115;
const CREATE_SUSPENDED: u32 = 0x0000_0004;
const STACK_SIZE_PARAM_IS_A_RESERVATION: u32 = 0x0001_0000;
const WAIT_OBJECT_0: u32 = 0;
const WAIT_TIMEOUT: u32 = 258;
const LOAD_AS_DATA: u32 = 0x2 | 0x20 | 0x40;
const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x4;

/// One image of the title: the executable or a DLL it ships.
pub struct TitleModule {
    /// File name, lower case (`game.exe`, `xboxbvhbuilder.dll`).
    pub name: String,
    /// Where it was read from.
    pub path: PathBuf,
    pub image: MappedImage,
    /// References held on the module: one per successful `LoadLibrary`, one
    /// per title module that imports from it, and one for the executable.
    /// At zero the module is detached, unregistered and unmapped.
    pub ref_count: AtomicU32,
    /// Title modules this one imports from (each holding one reference),
    /// released when this one is unloaded.
    deps: Mutex<Vec<&'static TitleModule>>,
}

impl TitleModule {
    pub fn base(&self) -> usize {
        self.image.base as usize
    }
    fn contains(&self, addr: usize) -> bool {
        addr >= self.base() && addr < self.base() + self.image.size
    }
}

#[derive(Default)]
struct Registry {
    modules: Vec<&'static TitleModule>,
    /// Mapped, not yet bound: `(name, base, exports)`, so a DLL that imports
    /// back from one being bound still finds its exports.
    pending: Vec<(String, usize, Vec<ExportFunc>)>,
    main: Option<&'static TitleModule>,
    search_dirs: Vec<PathBuf>,
    /// Cached lowercase filename -> full path map for `search_dirs` so IAT
    /// binding resolves title DLLs in O(1) without repeated `read_dir` scans.
    dll_cache: std::collections::HashMap<String, PathBuf>,
    /// Snapshot of `search_dirs` for which `dll_cache` was built.
    dll_cache_dirs: Vec<PathBuf>,
    /// DLLs bound but not yet attached, dependencies first.
    unattached: Vec<&'static TitleModule>,
    /// DLLs in successful process-attach order.
    attached: Vec<&'static TitleModule>,
}

fn registry() -> MutexGuard<'static, Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// A reentrant loader lock: `DllMain` may call `LoadLibrary`.
struct LoaderLock {
    owner: Mutex<(Option<ThreadId>, usize)>,
    free: Condvar,
}

struct LoaderGuard;

fn loader_lock() -> &'static LoaderLock {
    static LOCK: OnceLock<LoaderLock> = OnceLock::new();
    LOCK.get_or_init(|| LoaderLock {
        owner: Mutex::new((None, 0)),
        free: Condvar::new(),
    })
}

fn lock_loader() -> LoaderGuard {
    let lock = loader_lock();
    let me = std::thread::current().id();
    let mut st = lock.owner.lock().unwrap_or_else(|e| e.into_inner());
    while st.0.is_some_and(|t| t != me) {
        st = lock.free.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.0 = Some(me);
    st.1 += 1;
    LoaderGuard
}

impl Drop for LoaderGuard {
    fn drop(&mut self) {
        let lock = loader_lock();
        let mut st = lock.owner.lock().unwrap_or_else(|e| e.into_inner());
        st.1 -= 1;
        if st.1 == 0 {
            st.0 = None;
            lock.free.notify_one();
        }
    }
}

/// `C:\x\Foo` -> `foo.dll`; `bar.DLL` -> `bar.dll`.
fn module_file_name(raw: &str) -> String {
    let base = raw
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(raw)
        .to_ascii_lowercase();
    if base.contains('.') {
        base
    } else {
        format!("{base}.dll")
    }
}

fn find_module(name: &str) -> Option<&'static TitleModule> {
    registry().modules.iter().copied().find(|m| m.name == name)
}

pub(crate) fn module_by_handle(handle: usize) -> Option<&'static TitleModule> {
    registry()
        .modules
        .iter()
        .copied()
        .find(|m| m.base() == handle)
}

/// The title module containing `addr`: `(original name, base)`.
pub fn title_module_at(addr: usize) -> Option<(String, usize)> {
    registry()
        .modules
        .iter()
        .find(|m| m.contains(addr))
        .map(|m| (m.name.clone(), m.base()))
}

fn build_dll_cache(dirs: &[PathBuf]) -> std::collections::HashMap<String, PathBuf> {
    let mut cache = std::collections::HashMap::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() {
                let key = entry.file_name().to_string_lossy().to_ascii_lowercase();
                cache.entry(key).or_insert(path);
            }
        }
    }
    cache
}

/// The file of a DLL the title ships, if `name` is one (O(1) cached lookup).
fn title_dll_file(name: &str) -> Option<PathBuf> {
    let key = name.to_ascii_lowercase();
    let mut reg = registry();
    if reg.dll_cache_dirs != reg.search_dirs {
        reg.dll_cache = build_dll_cache(&reg.search_dirs);
        reg.dll_cache_dirs = reg.search_dirs.clone();
    }
    reg.dll_cache.get(&key).cloned()
}

/// Like [`title_dll_file`], refreshing the directory cache once on a miss
/// (for late runtime `LoadLibrary` calls).
fn title_dll_file_or_refresh(name: &str) -> Option<PathBuf> {
    if let Some(path) = title_dll_file(name) {
        return Some(path);
    }
    let key = name.to_ascii_lowercase();
    let mut reg = registry();
    reg.dll_cache = build_dll_cache(&reg.search_dirs);
    reg.dll_cache_dirs = reg.search_dirs.clone();
    reg.dll_cache.get(&key).cloned()
}

#[cfg(test)]
fn find_title_dll(dirs: &[PathBuf], name: &str) -> Option<PathBuf> {
    dirs.iter().find_map(|dir| {
        std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .find(|e| {
                e.file_name().to_string_lossy().eq_ignore_ascii_case(name) && e.path().is_file()
            })
            .map(|e| e.path())
    })
}

/// Whether imports of `dll` may come from the title's folder: only DLLs
/// that neither Strata nor the host serves.
fn may_be_title_dll(dll: &str) -> bool {
    matches!(
        classify_dll(dll),
        DllClass::TitleLocal | DllClass::NeedsStub
    )
}

struct TitleResolver {
    name: String,
    /// Title modules (file names) the image's imports were bound into,
    /// forwarder hops included.
    deps: Vec<String>,
}

impl ImportResolver for TitleResolver {
    fn mapped(&mut self, image: &MappedImage, _pe: &Pe64Info) {
        registry().pending.push((
            self.name.clone(),
            image.base as usize,
            image.exports.clone(),
        ));
    }

    fn resolve(&mut self, dll: &str, func: &str) -> Resolution {
        match crate::loader::resolve_without_title(dll, func) {
            r @ (Resolution::Hle(_) | Resolution::Host(_) | Resolution::Title(_)) => r,
            other if may_be_title_dll(dll) => match title_export_tracked(dll, func) {
                (Some(addr), visited) => {
                    for name in visited {
                        if name != self.name && !self.deps.contains(&name) {
                            self.deps.push(name);
                        }
                    }
                    let addr = crate::bink::wrap_title_export(dll, func, addr);
                    Resolution::Title(addr)
                }
                (None, _) if title_dll_file(&module_file_name(dll)).is_some() => {
                    Resolution::Unresolved
                }
                (None, _) => other,
            },
            other => other,
        }
    }

    fn module_handle(&mut self, dll: &str) -> Option<usize> {
        let name = module_file_name(dll);
        if let Some(m) = find_module(&name) {
            return Some(m.base());
        }
        if classify_dll(dll) == DllClass::StrataHle {
            return crate::hooks::hook_load_library(dll);
        }
        crate::loader::HostResolver.module_handle(dll)
    }
}

/// `dll!func` from a title DLL, mapping the DLL first if needed, and following
/// PE export forwarders with cycle and depth protection.
fn title_export(dll: &str, func: &str) -> Option<usize> {
    title_export_tracked(dll, func).0
}

/// As [`title_export`], also returning every title module (file name) the
/// lookup passed through, forwarder hops included.
fn title_export_tracked(dll: &str, func: &str) -> (Option<usize>, Vec<String>) {
    let mut visited = Vec::new();
    let addr = title_export_inner(dll, func, &mut visited);
    let mut names: Vec<String> = Vec::new();
    for (name, _) in visited {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    (addr, names)
}

fn resolve_export_from_list(
    base: usize,
    exports: &[ExportFunc],
    func: &str,
) -> Option<Result<usize, String>> {
    let entry = if let Some(ord) = func.strip_prefix("ordinal#") {
        let ord: u16 = ord.parse().ok()?;
        exports.iter().find(|e| e.ordinal == u32::from(ord))?
    } else {
        exports
            .iter()
            .find(|e| !e.name.is_empty() && e.name == func)?
    };
    if let Some(ref fwd) = entry.forwarder {
        return Some(Err(fwd.clone()));
    }
    if entry.rva == 0 {
        None
    } else {
        base.checked_add(entry.rva as usize).map(Ok)
    }
}

fn title_export_inner(dll: &str, func: &str, visited: &mut Vec<(String, String)>) -> Option<usize> {
    const MAX_FORWARD_DEPTH: usize = 8;
    if visited.len() >= MAX_FORWARD_DEPTH {
        crate::crash::log_line(&format!(
            "export forwarder chain exceeded depth limit at {dll}!{func}"
        ));
        return None;
    }
    if !crate::loader::is_simple_dll_filename(dll) {
        crate::crash::log_line(&format!("rejected non-simple title DLL import name: {dll}"));
        return None;
    }
    let name = module_file_name(dll);
    let key = (name.clone(), func.to_string());
    if visited.contains(&key) {
        crate::crash::log_line(&format!("detected export forwarder cycle at {name}!{func}"));
        return None;
    }
    visited.push(key);

    let follow_forwarder = |fwd: &str, visited: &mut Vec<(String, String)>| -> Option<usize> {
        let (target_dll, target_sym) = crate::pe::parse_forwarder(fwd)?;
        match crate::loader::resolve_without_title(&target_dll, &target_sym) {
            Resolution::Hle(a) | Resolution::Host(a) | Resolution::Title(a) => Some(a),
            _ => title_export_inner(&target_dll, &target_sym, visited),
        }
    };

    if let Some(m) = find_module(&name) {
        if let Some(addr) = m.image.export(func) {
            return Some(addr);
        }
        if let Some(fwd) = m.image.export_forwarder(func) {
            return follow_forwarder(fwd, visited);
        }
        return None;
    }
    let pending = registry()
        .pending
        .iter()
        .find(|(n, ..)| *n == name)
        .map(|(_, base, exports)| (*base, exports.clone()));
    if let Some((base, exports)) = pending {
        return match resolve_export_from_list(base, &exports, func)? {
            Ok(addr) => Some(addr),
            Err(fwd) => follow_forwarder(&fwd, visited),
        };
    }
    let path = title_dll_file(&name)?;
    match load_module(&name, &path) {
        Ok(m) => {
            if let Some(addr) = m.image.export(func) {
                return Some(addr);
            }
            if let Some(fwd) = m.image.export_forwarder(func) {
                return follow_forwarder(fwd, visited);
            }
            None
        }
        Err(MapError::Pe32Skipped) => {
            crate::crash::log_line(&format!(
                "skipped 32-bit side-by-side DLL {}",
                path.display()
            ));
            None
        }
        Err(e) => {
            crate::crash::log_line(&format!("cannot load title DLL {}: {e}", path.display()));
            None
        }
    }
}

/// Maps and binds one title image (its own title DLLs first) and registers it.
fn load_module(name: &str, path: &Path) -> Result<&'static TitleModule, MapError> {
    let _lock = lock_loader();
    if let Some(m) = find_module(name) {
        return Ok(m);
    }
    if process_detach_started() {
        return Err(MapError::ExecFailed(
            "title process detach is in progress".into(),
        ));
    }
    let bytes = std::fs::read(path).map_err(|source| MapError::Read {
        path: path.to_owned(),
        source,
    })?;
    let mut resolver = TitleResolver {
        name: name.to_owned(),
        deps: Vec::new(),
    };
    let result = MappedImage::load_with_owned(bytes, &mut resolver);
    registry().pending.retain(|(n, ..)| n != name);
    let image = result?;
    // Each title module bound into holds a reference for this importer.
    // (A module still being bound further up the stack, an import cycle,
    // is not registered yet and is not counted.)
    let deps: Vec<&'static TitleModule> = resolver
        .deps
        .iter()
        .filter_map(|dep| find_module(dep))
        .collect();
    for dep in &deps {
        dep.ref_count.fetch_add(1, Ordering::AcqRel);
    }
    let module: &'static TitleModule = Box::leak(Box::new(TitleModule {
        name: name.to_owned(),
        path: path.to_owned(),
        image,
        ref_count: AtomicU32::new(0),
        deps: Mutex::new(deps),
    }));
    let mut reg = registry();
    reg.modules.push(module);
    if module.image.is_dll {
        reg.unattached.push(module);
    }
    Ok(module)
}

/// Drops one reference to `m`. At zero it is detached (`DLL_PROCESS_DETACH`),
/// unregistered, its own references on its dependencies are dropped in turn,
/// and it is unmapped, so a later `LoadLibrary` maps it afresh. The
/// executable is never unloaded. Returns `false` when `m` held no reference.
fn release_module(m: &'static TitleModule) -> bool {
    let _lock = lock_loader();
    if process_detach_started() {
        // The remaining detach callbacks can still call into this image.
        return true;
    }
    if registry().main.is_some_and(|main| std::ptr::eq(main, m)) {
        return true;
    }
    let previous = m
        .ref_count
        .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
    match previous {
        Err(_) => false,
        Ok(1) => {
            // SAFETY: the module's imports remain bound while detaching.
            unsafe { m.image.detach() };
            retire_modules(&[m]);
            true
        }
        Ok(_) => true,
    }
}

/// Unregisters `batch` (modules being unloaded together, none attached any
/// more), drops their references on modules outside the batch, and unmaps
/// them.
fn retire_modules(batch: &[&'static TitleModule]) {
    let in_batch = |m: &TitleModule| batch.iter().any(|b| std::ptr::eq(*b, m));
    {
        let mut reg = registry();
        reg.modules.retain(|m| !in_batch(m));
        reg.unattached.retain(|m| !in_batch(m));
        reg.attached.retain(|m| !in_batch(m));
    }
    for m in batch {
        let deps = std::mem::take(&mut *m.deps.lock().unwrap_or_else(|e| e.into_inner()));
        for dep in deps.into_iter().filter(|d| !in_batch(d)) {
            release_module(dep);
        }
    }
    for m in batch {
        crate::crash::log_line(&format!("unloaded title module {}", m.name));
        // SAFETY: unregistered and detached: no title code reaches it through
        // the loader any more. (Code still running in it would fault, as it
        // would after `FreeLibrary` on Windows.)
        unsafe { m.image.release_mapping() };
    }
}

/// Unloads the modules queued for attach from position `start` on: those a
/// failed load mapped and bound before it failed. Earlier entries belong to
/// an outer load still in progress on this thread (a `DllMain` loading).
fn discard_unattached_from(start: usize) {
    let _lock = lock_loader();
    let batch: Vec<_> = {
        let mut reg = registry();
        let start = start.min(reg.unattached.len());
        reg.unattached.drain(start..).collect()
    };
    if !batch.is_empty() {
        retire_modules(&batch);
    }
}

/// Attaches every DLL bound since the last call, dependencies first.
///
/// If any `DllMain` returns `FALSE`, the whole batch fails as one load does
/// on Windows: the DLLs attached in it are detached in reverse order, and
/// they, the failed one and the ones not yet attached are unregistered and
/// unmapped, dropping their references on modules loaded earlier. None of
/// them is left registered half-initialized.
fn attach_pending() -> Result<(), String> {
    attach_pending_from(0)
}

/// As [`attach_pending`] for the queue entries from `start` on, which a load
/// nested in an outer one's `DllMain` added (the outer entries are the outer
/// load's to attach or roll back).
fn attach_pending_from(start: usize) -> Result<(), String> {
    let _lock = lock_loader();
    let mut attached_this_batch: Vec<&'static TitleModule> = Vec::new();
    loop {
        let next = {
            let mut reg = registry();
            if reg.unattached.len() <= start {
                return Ok(());
            }
            reg.unattached.remove(start)
        };
        // SAFETY: the DLL's imports are bound; this is its loader attach.
        if !unsafe { next.image.attach() } {
            crate::crash::log_line(&format!("DllMain of {} returned FALSE", next.name));
            for dep in attached_this_batch.iter().rev() {
                // SAFETY: attached above; imports still bound.
                unsafe { dep.image.detach() };
            }
            let mut batch = attached_this_batch;
            batch.push(next);
            {
                let mut reg = registry();
                let start = start.min(reg.unattached.len());
                batch.extend(reg.unattached.drain(start..));
            }
            retire_modules(&batch);
            return Err(next.name.clone());
        }
        attached_this_batch.push(next);
        registry().attached.push(next);
    }
}

/// Tells every attached title module the Windows loader does not already
/// tell (no entry thunk: see `loader::add_notify_thunk`) of a thread event.
fn notify_all(reason: u32) {
    if process_detach_started() {
        return;
    }
    let modules: Vec<&'static TitleModule> = registry().modules.clone();
    for m in modules
        .into_iter()
        .filter(|m| m.image.is_attached() && !m.image.thread_notices)
    {
        // SAFETY: attached modules are bound.
        unsafe { m.image.notify(reason) };
    }
}

/// How a title is loaded.
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    pub unimplemented: UnimplementedPolicy,
    /// Folder searched for the DLLs the title ships; the executable's own
    /// folder when `None`.
    pub search_dir: Option<PathBuf>,
    /// Console drives and the host folders behind them.
    pub mounts: Vec<(char, PathBuf)>,
    /// Parent of isolated overlay, save, temporary, and log folders.
    pub title_data_root: Option<PathBuf>,
    /// Install the crash reporter, logging to this file (or the default).
    pub crash_reporter: Option<Option<PathBuf>>,
}

/// A loaded title.
pub struct Title {
    pub main: &'static TitleModule,
}

static TITLE_DATA: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

pub fn data_path() -> Option<&'static Path> {
    TITLE_DATA.get().map(PathBuf::as_path)
}

/// Loads a title executable and every DLL it ships that it imports.
/// Nothing runs until [`Title::run`].
pub fn load_title(path: &Path, opts: &LoadOptions) -> Result<Title, MapError> {
    crate::stubs::set_policy(opts.unimplemented);
    if !path.exists() {
        return Err(MapError::Read {
            path: path.to_owned(),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "title executable not found"),
        });
    }
    let package_dir_raw = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let package_dir_abs =
        std::path::absolute(package_dir_raw).unwrap_or_else(|_| package_dir_raw.to_path_buf());
    let package_dir = package_dir_abs.as_path();
    let data = if let Some(root) = &opts.title_data_root {
        let dir = crate::vfs::title_data_dir(root, path).map_err(|source| MapError::Read {
            path: path.to_owned(),
            source,
        })?;
        for name in ["saves", "temp", "logs"] {
            let path = dir.join(name);
            std::fs::create_dir_all(&path).map_err(|source| MapError::Io { path, source })?;
        }
        if TITLE_DATA.get_or_init(|| dir.clone()) != &dir {
            return Err(MapError::ExecFailed(
                "title data is already bound for this process".into(),
            ));
        }
        Some(dir)
    } else {
        None
    };
    if let Some(log) = &opts.crash_reporter {
        crate::crash::install(
            log.clone()
                .or_else(|| data.as_ref().map(|dir| dir.join("logs").join("crash.log"))),
        );
    }
    crate::watch::install();
    {
        let mut vfs = crate::vfs::global()
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(data) = &data {
            for drive in ['G', 'D'] {
                vfs.mount(drive, package_dir);
                vfs.overlay(drive, data.join("overlay"));
            }
            vfs.mount('S', data.join("saves"));
            vfs.mount('T', data.join("temp"));
        } else {
            let _ = vfs.mount_package_dir(package_dir);
            let fallback_temp = std::env::temp_dir().join("strata-temp");
            let _ = std::fs::create_dir_all(&fallback_temp);
            vfs.mount('T', fallback_temp);
        }
        for (drive, root) in &opts.mounts {
            vfs.mount(*drive, root);
        }
        if crate::envx::var("STRATA_MODS").is_ok_and(|v| v == "1") {
            let mods_dir = crate::envx::var_os("STRATA_MODS_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| package_dir.join("mods"));
            vfs.set_mods_root(mods_dir);
        }
    }
    let mut dirs = Vec::new();
    if let Some(dir) = &opts.search_dir {
        dirs.push(dir.clone());
    }
    if !dirs.iter().any(|dir| dir == package_dir) {
        dirs.push(package_dir.to_path_buf());
    }
    {
        let mut reg = registry();
        reg.dll_cache = build_dll_cache(&dirs);
        reg.dll_cache_dirs = dirs.clone();
        reg.search_dirs = dirs;
    }
    let name = module_file_name(&path.to_string_lossy());
    let main = match load_module(&name, path) {
        Ok(main) => main,
        Err(e) => {
            discard_unattached_from(0);
            crate::crash::log_line(&format!(
                "cannot load {} at the {} stage: {e}",
                path.display(),
                e.stage()
            ));
            return Err(e);
        }
    };
    // The executable holds itself; it is never unloaded.
    main.ref_count.fetch_add(1, Ordering::AcqRel);
    // The GXDK edition picks the console queue and list layouts.
    // SAFETY: the mapped main image, `size` bytes.
    if let Some(edition) =
        unsafe { crate::d3d12_abi::gxdk_edition_in_image(main.image.base, main.image.size) }
    {
        crate::d3d12_abi::set_title_gxdk_edition(edition);
        crate::crash::log_line(&format!(
            "{name}: built with GXDK {edition} ({:?} D3D12.X tables)",
            crate::d3d12_abi::title_edition()
        ));
    }
    // SAFETY: `main.image` is a live mapped executable image.
    if unsafe { crate::thunks::xmem_adopt_title_hooks(&main.image) } {
        crate::crash::log_line(&format!("{name}: adopted __XMemAllocationHooks__"));
    }
    let report = &main.image.bind_report;
    if report.stubbed() > 0 {
        crate::crash::log_line(&format!(
            "{name}: {} import(s) bound to implementations, {} to stubs that do not perform the call: {}",
            report.bound(),
            report.stubbed(),
            report
                .unresolved
                .iter()
                .chain(&report.deferred)
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let import_names: Vec<&str> = main.image.import_dlls.iter().map(String::as_str).collect();
    if crate::loader::looks_like_pc_exe(&import_names) {
        eprintln!(
            "[strata-hle] WARNING: '{name}' appears to be a standard PC binary rather than an Xbox/GDK console title"
        );
    }
    registry().main = Some(main);
    Ok(Title { main })
}

static GUEST_MAIN_TID: AtomicU32 = AtomicU32::new(0);
static STARTUP_ATTACH_FAILED: Mutex<Option<String>> = Mutex::new(None);
static EXIT_REQUESTED: AtomicBool = AtomicBool::new(false);
static EXIT_CODE: AtomicU32 = AtomicU32::new(0);
static EXIT_FORCED: AtomicBool = AtomicBool::new(false);
// The high bit closes guest thread registration once process detach begins.
const DETACH_STARTED: u32 = 1 << 31;
static GUEST_WORKERS: AtomicU32 = AtomicU32::new(0);
static DETACH_ON_EXIT: AtomicBool = AtomicBool::new(false);
static DETACH_COMPLETED: AtomicBool = AtomicBool::new(false);
/// Milliseconds since [`epoch`] at which an exit was first requested, plus one
/// (0 = never).
static EXIT_REQUESTED_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn epoch() -> std::time::Instant {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    *EPOCH.get_or_init(std::time::Instant::now)
}

fn request_exit(code: u32) {
    EXIT_CODE.store(code, Ordering::SeqCst);
    EXIT_REQUESTED.store(true, Ordering::SeqCst);
    let now = epoch().elapsed().as_millis() as u64 + 1;
    let _ = EXIT_REQUESTED_AT.compare_exchange(0, now, Ordering::SeqCst, Ordering::SeqCst);
}

/// How long ago the first exit request was made.
fn exit_requested_for() -> Option<std::time::Duration> {
    match EXIT_REQUESTED_AT.load(Ordering::SeqCst) {
        0 => None,
        at => Some(
            epoch()
                .elapsed()
                .saturating_sub(std::time::Duration::from_millis(at - 1)),
        ),
    }
}

fn grace_expired(since: std::time::Duration, grace: std::time::Duration) -> bool {
    since >= grace
}

fn parse_ms(value: Option<&str>) -> Option<std::time::Duration> {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(std::time::Duration::from_millis)
}

/// Time the guest main thread gets to unwind after an exit request
/// (`STRATA_EXIT_GRACE_MS`, default 5 s).
fn exit_grace() -> std::time::Duration {
    parse_ms(crate::envx::var("STRATA_EXIT_GRACE_MS").ok().as_deref())
        .unwrap_or(std::time::Duration::from_secs(5))
}

/// Optional wall-clock limit for a run (`STRATA_RUN_TIMEOUT_MS`; 0/unset = none).
fn run_timeout() -> Option<std::time::Duration> {
    parse_ms(crate::envx::var("STRATA_RUN_TIMEOUT_MS").ok().as_deref()).filter(|d| !d.is_zero())
}

/// True when the last run had to terminate a guest main thread that did not
/// stop within the grace period.
pub fn exit_was_forced() -> bool {
    EXIT_FORCED.load(Ordering::SeqCst)
}

pub(crate) fn process_detach_started() -> bool {
    GUEST_WORKERS.load(Ordering::Acquire) & DETACH_STARTED != 0
}

/// Outcome of guest process-detach notifications for the run report.
pub fn process_detach_status() -> &'static str {
    if DETACH_COMPLETED.load(Ordering::Acquire) {
        "completed"
    } else if process_detach_started() {
        "interrupted"
    } else {
        "not-run"
    }
}

/// Finishes the guest on its main thread, keeping its TLS and module mappings
/// intact for process callbacks. The host can still collect reports afterward.
fn detach_for_exit(main: &'static TitleModule, code: u32) {
    if !DETACH_ON_EXIT.load(Ordering::Acquire) || !main.image.is_attached() {
        return;
    }
    match GUEST_WORKERS.compare_exchange(0, DETACH_STARTED, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => {}
        Err(state) if state & DETACH_STARTED != 0 => return,
        Err(_) => {
            crate::crash::log_line(
                "skipped title process detach because guest worker threads may still be running",
            );
            return;
        }
    }
    if !EXIT_REQUESTED.load(Ordering::SeqCst) {
        // The existing exit grace period also bounds a stuck detach callback.
        request_exit(code);
    }
    let attached = registry().attached.clone();
    for module in attached.into_iter().rev().chain(std::iter::once(main)) {
        // SAFETY: each image is still mapped with its imports bound.
        unsafe { module.image.detach_at_exit() };
    }
    DETACH_COMPLETED.store(true, Ordering::Release);
}

unsafe extern "win64" fn guest_main(param: *mut c_void) -> u32 {
    console_float_mode();
    // SAFETY: `param` is the leaked `&'static TitleModule` from `run`.
    let main = unsafe { &*(param as *const TitleModule) };
    if let Err(failed) = attach_pending() {
        crate::crash::log_line(&format!(
            "aborting title startup: DllMain of {failed} returned FALSE"
        ));
        *STARTUP_ATTACH_FAILED
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(failed);
        return ERROR_DLL_INIT_FAILED;
    }
    // SAFETY: imports bound; this is the title's main thread.
    unsafe { main.image.attach_main_thread() };
    // `PEB.ImageBaseAddress` names the title for `GetModuleHandle(NULL)`, and
    // an executable's entry point receives the PEB in `rcx`.
    let previous_base = unsafe { crate::loader::set_peb_image_base(main.image.base as usize) };
    let entry: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(main.image.entry_point) };
    let code = unsafe { entry(crate::loader::current_peb()) };
    detach_for_exit(main, code);
    unsafe { crate::loader::set_peb_image_base(previous_base) };
    code
}

impl Title {
    pub fn modules(&self) -> Vec<&'static TitleModule> {
        registry().modules.clone()
    }

    /// Attaches the title's DLLs, then runs the executable's entry point on
    /// a thread of its own and waits for it. Returns the exit code, whether
    /// the entry point returned or the title called `exit`/`ExitProcess`.
    pub fn run(&self) -> Result<u32, MapError> {
        self.run_inner(false)
    }

    /// Runs a title in a dedicated launcher process. On clean guest exit,
    /// delivers process-detach notifications before the host collects reports.
    pub fn run_to_process_exit(&self) -> Result<u32, MapError> {
        self.run_inner(true)
    }

    fn run_inner(&self, detach_on_exit: bool) -> Result<u32, MapError> {
        if self.main.image.entry_point == 0 {
            return Err(MapError::ExecFailed("image has no entry point".into()));
        }
        EXIT_REQUESTED.store(false, Ordering::SeqCst);
        EXIT_REQUESTED_AT.store(0, Ordering::SeqCst);
        EXIT_FORCED.store(false, Ordering::SeqCst);
        DETACH_ON_EXIT.store(detach_on_exit, Ordering::Release);
        *STARTUP_ATTACH_FAILED
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        let _veh = crate::veh::VehGuard::install();
        crate::threads::boost_process_priority_on_launch();
        crate::stacks::schedule_from_env();
        struct WatchdogStopGuard;
        impl Drop for WatchdogStopGuard {
            fn drop(&mut self) {
                crate::stacks::stop_watchdogs();
            }
        }
        let _watchdog_stop = WatchdogStopGuard;
        let mut tid = 0u32;
        // SAFETY: `guest_main` takes the leaked module; the stack is the
        // header's reservation (8 MiB at least, like the console). Keep it
        // suspended until even an immediate ExitProcess will see its guest ID.
        let handle = unsafe {
            CreateThread(
                std::ptr::null_mut(),
                self.main.image.guest_stack_size(),
                guest_main,
                self.main as *const TitleModule as *mut c_void,
                CREATE_SUSPENDED | STACK_SIZE_PARAM_IS_A_RESERVATION,
                &mut tid,
            )
        };
        if handle.is_null() {
            return Err(MapError::ExecFailed(format!(
                "CreateThread: {}",
                std::io::Error::last_os_error()
            )));
        }
        GUEST_MAIN_TID.store(tid, Ordering::SeqCst);
        // SAFETY: this is the handle to the suspended guest main thread.
        if unsafe { ResumeThread(handle) } == u32::MAX {
            let error = std::io::Error::last_os_error();
            unsafe {
                TerminateThread(handle, 1);
                CloseHandle(handle);
            }
            GUEST_MAIN_TID.store(0, Ordering::SeqCst);
            return Err(MapError::ExecFailed(format!("ResumeThread: {error}")));
        }

        let grace = exit_grace();
        let run_limit = run_timeout();
        let started = std::time::Instant::now();
        let mut limit_hit = false;
        // Bounded wait: a title that asked to exit but whose main thread is
        // wedged (or any run past `STRATA_RUN_TIMEOUT_MS`) is stopped here, so
        // the caller can still flush its report instead of hanging forever or
        // being killed from another thread.
        let result = loop {
            // SAFETY: our own thread handle.
            match unsafe { WaitForSingleObject(handle, 100) } {
                WAIT_OBJECT_0 => {
                    let mut code = 0;
                    if unsafe { GetExitCodeThread(handle, &mut code) } == 0 {
                        let error = std::io::Error::last_os_error();
                        break Err(MapError::ExecFailed(format!("GetExitCodeThread: {error}")));
                    }
                    break Ok(code);
                }
                WAIT_TIMEOUT => {}
                _ => {
                    let error = std::io::Error::last_os_error();
                    break Err(MapError::ExecFailed(format!(
                        "WaitForSingleObject: {error}"
                    )));
                }
            }
            if !limit_hit && run_limit.is_some_and(|l| started.elapsed() >= l) {
                limit_hit = true;
                crate::crash::log_line(&format!(
                    "run time limit of {} ms reached; asking the title to stop",
                    run_limit.map_or(0, |l| l.as_millis())
                ));
                request_exit(124);
            }
            if let Some(since) = exit_requested_for()
                && grace_expired(since, grace)
            {
                crate::crash::log_line(&format!(
                    "guest main thread did not stop within {} ms of the exit request (code {}); terminating it",
                    grace.as_millis(),
                    EXIT_CODE.load(Ordering::SeqCst)
                ));
                let code = EXIT_CODE.load(Ordering::SeqCst);
                // SAFETY: our own thread handle. The guest may be holding host
                // locks, so the caller bounds reporting and teardown.
                if unsafe { TerminateThread(handle, code) } == 0 {
                    let error = std::io::Error::last_os_error();
                    break Err(MapError::ExecFailed(format!("TerminateThread: {error}")));
                }
                EXIT_FORCED.store(true, Ordering::SeqCst);
                // TerminateThread requests termination asynchronously. Confirm
                // it before starting teardown, with a bound on kernel waits.
                break match unsafe { WaitForSingleObject(handle, 1_000) } {
                    WAIT_OBJECT_0 => Ok(code),
                    WAIT_TIMEOUT => Err(MapError::ExecFailed(
                        "guest main thread did not stop after TerminateThread".into(),
                    )),
                    _ => Err(MapError::ExecFailed(format!(
                        "waiting for forced guest termination: {}",
                        std::io::Error::last_os_error()
                    ))),
                };
            }
        };
        // SAFETY: our own thread handle.
        unsafe { CloseHandle(handle) };
        GUEST_MAIN_TID.store(0, Ordering::SeqCst);
        let requested = EXIT_REQUESTED.swap(false, Ordering::SeqCst);
        let code = result?;
        if exit_was_forced() {
            return Ok(code);
        }
        crate::input::stop_all_rumble();
        if let Some(module) = STARTUP_ATTACH_FAILED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            return Err(MapError::AttachFailed {
                module,
                reason: "DllMain returned FALSE".into(),
            });
        }
        Ok(if requested {
            EXIT_CODE.load(Ordering::SeqCst)
        } else {
            code
        })
    }
}

// ---------------------------------------------------------------------------
// Process exit
// ---------------------------------------------------------------------------

/// Ends the title, not the process: the guest's main thread stops and
/// [`Title::run`] returns `code`. Outside a running title, the host's own
/// `ExitProcess`.
fn title_exit(code: u32) -> ! {
    crate::input::stop_all_rumble();
    if code != 0 {
        // A failing exit is otherwise silent: say who asked for it.
        crate::crash::log_current_stack(&format!(
            "title requested exit with code {code} (0x{code:08X}); caller stack:"
        ));
    }
    if GUEST_MAIN_TID.load(Ordering::SeqCst) == 0 {
        type ExitProcess = unsafe extern "win64" fn(u32) -> !;
        // SAFETY: the host export has this signature.
        let real: ExitProcess =
            unsafe { std::mem::transmute(host_fn!("kernel32.dll", "ExitProcess")) };
        unsafe { real(code) }
    }
    request_exit(code);
    let _ = crate::gdk_save::settle_for_exit(std::time::Duration::from_secs(5));
    if GUEST_MAIN_TID.load(Ordering::SeqCst) == unsafe { GetCurrentThreadId() } {
        let main = registry().main;
        if let Some(main) = main {
            detach_for_exit(main, code);
        }
    }
    // The host thread in `Title::run` owns the bounded wait for the main
    // thread (and its forced termination after the grace period); this thread
    // just ends. No `TerminateProcess`: the report must still be written.
    // SAFETY: plain thread call; no Rust locals with destructors are live.
    unsafe { ExitThread(code) }
}

unsafe extern "win64" fn hook_exit_process(code: u32) -> ! {
    title_exit(code)
}

unsafe extern "C" fn hook_crt_exit(code: i32) -> ! {
    title_exit(code as u32)
}

/// `abort` / `terminate` / `_invalid_parameter_noinfo_noreturn`: the CRT
/// ends the process (exit code 3 or a fail-fast) without a message, so the
/// crash log records who gave up. The real function then runs unchanged, so
/// the title's own `SIGABRT` / `set_terminate` handlers still see the call.
fn title_abort(what: &str, real: &'static str) -> ! {
    crate::crash::log_current_stack(&format!("title called {what}; caller stack:"));
    crate::crash::flush_log(std::time::Duration::from_secs(3));
    let addr = crate::loader::host_export("ucrtbase.dll", real);
    if addr == 0 {
        // The CRT's own exit code for `abort`.
        title_exit(3)
    }
    type NoReturn = unsafe extern "C" fn() -> !;
    // SAFETY: these ucrtbase exports take no arguments and do not return.
    let f: NoReturn = unsafe { std::mem::transmute(addr) };
    unsafe { f() }
}

unsafe extern "C" fn hook_crt_abort() -> ! {
    title_abort("abort()", "abort")
}

unsafe extern "C" fn hook_crt_terminate() -> ! {
    title_abort("std::terminate()", "terminate")
}

unsafe extern "C" fn hook_invalid_parameter_noreturn() -> ! {
    title_abort(
        "_invalid_parameter_noinfo_noreturn()",
        "_invalid_parameter_noinfo_noreturn",
    )
}

unsafe extern "win64" fn hook_terminate_process(process: Handle, code: u32) -> i32 {
    // `GetCurrentProcess()` is the pseudo handle -1; a real handle can name
    // this process too.
    let own = process as isize == -1 || {
        type GetProcessId = unsafe extern "win64" fn(Handle) -> u32;
        type GetCurrentProcessId = unsafe extern "win64" fn() -> u32;
        // SAFETY: host exports with these signatures; `process` is only queried.
        unsafe {
            let pid: GetProcessId = std::mem::transmute(host_fn!("kernel32.dll", "GetProcessId"));
            let me: GetCurrentProcessId =
                std::mem::transmute(host_fn!("kernel32.dll", "GetCurrentProcessId"));
            pid(process) == me()
        }
    };
    if own {
        if GUEST_MAIN_TID.load(Ordering::SeqCst) != 0 {
            title_exit(code)
        }
        crate::crash::log_current_stack(&format!(
            "title terminated its own process with code {code} (0x{code:08X}); caller stack:"
        ));
        crate::crash::flush_log(std::time::Duration::from_secs(3));
    }
    type F = unsafe extern "win64" fn(Handle, u32) -> i32;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "TerminateProcess")) };
    unsafe { real(process, code) }
}

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

struct Start {
    proc_: usize,
    param: *mut c_void,
    void_ret: bool,
}

impl Drop for Start {
    fn drop(&mut self) {
        GUEST_WORKERS.fetch_sub(1, Ordering::AcqRel);
    }
}

fn boxed_start(proc_: usize, param: *mut c_void, void_ret: bool) -> Option<*mut c_void> {
    GUEST_WORKERS
        .try_update(Ordering::AcqRel, Ordering::Acquire, |state| {
            (state < DETACH_STARTED - 1).then_some(state + 1)
        })
        .ok()?;
    Some(Box::into_raw(Box::new(Start {
        proc_,
        param,
        void_ret,
    })) as *mut c_void)
}

/// Gives the calling thread the console's floating point mode: denormal results and inputs count as
/// zero. With the host's, title code that decays values towards zero (its audio mixer, animation
/// blends) runs into slow denormal arithmetic it never met. `STRATA_DENORMALS=keep` turns it off.
fn console_float_mode() {
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *KEEP.get_or_init(|| crate::envx::var("STRATA_DENORMALS").is_ok_and(|v| v.trim() == "keep"))
    {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        const FTZ_DAZ: u32 = 0x8000 | 0x0040;
        let mut csr = 0u32;
        // SAFETY: reads and writes this thread's SSE control word; only its
        // two denormal bits change.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack));
            csr |= FTZ_DAZ;
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack));
        }
    }
}

unsafe extern "win64" fn thread_trampoline(p: *mut c_void) -> u32 {
    // SAFETY: `p` is a `Box<Start>` made by `boxed_start`.
    let start = unsafe { Box::from_raw(p as *mut Start) };
    console_float_mode();
    notify_all(DLL_THREAD_ATTACH);
    let code = if start.void_ret {
        // SAFETY: the title's `_beginthread` routine.
        let f: VoidThreadProc = unsafe { std::mem::transmute(start.proc_) };
        unsafe { f(start.param) };
        0
    } else {
        // SAFETY: the title's thread routine.
        let f: ThreadProc = unsafe { std::mem::transmute(start.proc_) };
        unsafe { f(start.param) }
    };
    notify_all(DLL_THREAD_DETACH);
    code
}

unsafe extern "C" fn void_trampoline(p: *mut c_void) {
    // SAFETY: as `thread_trampoline`.
    unsafe { thread_trampoline(p) };
}

unsafe extern "win64" fn hook_create_thread(
    sa: *mut c_void,
    stack: usize,
    start: Option<ThreadProc>,
    param: *mut c_void,
    flags: u32,
    tid: *mut u32,
) -> Handle {
    let Some(start) = start else {
        // SAFETY: no preconditions. ERROR_INVALID_PARAMETER, as the host says.
        unsafe { SetLastError(87) };
        return std::ptr::null_mut();
    };
    let Some(boxed) = boxed_start(start as usize, param, false) else {
        unsafe { SetLastError(ERROR_SHUTDOWN_IN_PROGRESS) };
        return std::ptr::null_mut();
    };
    // SAFETY: the trampoline owns `boxed` once the thread starts.
    let h = unsafe { CreateThread(sa, stack, thread_trampoline, boxed, flags, tid) };
    if h.is_null() {
        // SAFETY: the thread never started; we still own it.
        drop(unsafe { Box::from_raw(boxed as *mut Start) });
    }
    h
}

unsafe extern "C" fn hook_begin_thread_ex(
    security: *mut c_void,
    stack: u32,
    start: usize,
    arg: *mut c_void,
    flags: u32,
    thrdaddr: *mut u32,
) -> usize {
    type F =
        unsafe extern "C" fn(*mut c_void, u32, ThreadProc, *mut c_void, u32, *mut u32) -> usize;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("ucrtbase.dll", "_beginthreadex")) };
    let Some(boxed) = boxed_start(start, arg, false) else {
        return 0;
    };
    let h = unsafe { real(security, stack, thread_trampoline, boxed, flags, thrdaddr) };
    if h == 0 {
        drop(unsafe { Box::from_raw(boxed as *mut Start) });
    }
    h
}

unsafe extern "C" fn hook_begin_thread(start: usize, stack: u32, arg: *mut c_void) -> usize {
    type F = unsafe extern "C" fn(VoidThreadProc, u32, *mut c_void) -> usize;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("ucrtbase.dll", "_beginthread")) };
    let Some(boxed) = boxed_start(start, arg, true) else {
        return usize::MAX;
    };
    let h = unsafe { real(void_trampoline, stack, boxed) };
    if h == usize::MAX {
        drop(unsafe { Box::from_raw(boxed as *mut Start) });
    }
    h
}

// ---------------------------------------------------------------------------
// Library loader
// ---------------------------------------------------------------------------

/// # Safety
/// `p` is null or a NUL-terminated UTF-16 string.
unsafe fn wide_str(p: *const u16) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let len = (0..).take_while(|&i| unsafe { *p.add(i) } != 0).count();
    Some(String::from_utf16_lossy(unsafe {
        std::slice::from_raw_parts(p, len)
    }))
}

/// # Safety
/// `p` is null or a NUL-terminated string.
unsafe fn ansi_str(p: *const i8) -> Option<String> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

/// What `LoadLibrary` of `raw` gives the title, or `None` to ask the host.
fn load_library_for_title(raw: &str, flags: u32) -> Option<Handle> {
    if flags & LOAD_AS_DATA != 0 {
        return None;
    }
    if flags == 0
        && let Some(module) = crate::loader::load_system_media_foundation(raw)
    {
        return Some(module);
    }
    let name = module_file_name(raw);
    if classify_dll(&name) == DllClass::StrataHle {
        return crate::hooks::hook_load_library(&name).map(|h| h as Handle);
    }
    if let Some(m) = find_module(&name) {
        // A module still in a pending batch (its load running further up
        // this thread's stack) is handed out as Windows does for nested loads.
        m.ref_count.fetch_add(1, Ordering::AcqRel);
        return Some(m.image.module);
    }
    if !crate::loader::is_simple_dll_filename(raw) {
        return None;
    }
    if !may_be_title_dll(&name) {
        return None;
    }
    let path = title_dll_file_or_refresh(&name)?;
    let _lock = lock_loader();
    let start = registry().unattached.len();
    match load_module(&name, &path) {
        Ok(m) => match attach_pending_from(start) {
            Ok(()) => {
                m.ref_count.fetch_add(1, Ordering::AcqRel);
                Some(m.image.module)
            }
            Err(failed) => {
                crate::crash::log_line(&format!(
                    "LoadLibrary({raw}) failed: DllMain of {failed} returned FALSE"
                ));
                // SAFETY: no preconditions.
                unsafe { SetLastError(ERROR_DLL_INIT_FAILED) };
                Some(std::ptr::null_mut())
            }
        },
        Err(e) => {
            // Dependencies mapped for it are not left registered unattached.
            discard_unattached_from(start);
            crate::crash::log_line(&format!(
                "LoadLibrary({raw}) failed at the {} stage: {e}",
                e.stage()
            ));
            // SAFETY: no preconditions.
            unsafe { SetLastError(ERROR_MOD_NOT_FOUND) };
            Some(std::ptr::null_mut())
        }
    }
}

unsafe extern "win64" fn hook_load_library_w(name: *const u16) -> Handle {
    unsafe { hook_load_library_ex_w(name, std::ptr::null_mut(), 0) }
}

unsafe extern "win64" fn hook_load_library_a(name: *const i8) -> Handle {
    unsafe { hook_load_library_ex_a(name, std::ptr::null_mut(), 0) }
}

unsafe extern "win64" fn hook_load_library_ex_w(
    name: *const u16,
    file: Handle,
    flags: u32,
) -> Handle {
    if let Some(h) = unsafe { wide_str(name) }.and_then(|n| load_library_for_title(&n, flags)) {
        return h;
    }
    type F = unsafe extern "win64" fn(*const u16, Handle, u32) -> Handle;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "LoadLibraryExW")) };
    unsafe { real(name, file, flags) }
}

unsafe extern "win64" fn hook_load_library_ex_a(
    name: *const i8,
    file: Handle,
    flags: u32,
) -> Handle {
    if let Some(h) = unsafe { ansi_str(name) }.and_then(|n| load_library_for_title(&n, flags)) {
        return h;
    }
    type F = unsafe extern "win64" fn(*const i8, Handle, u32) -> Handle;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "LoadLibraryExA")) };
    unsafe { real(name, file, flags) }
}

unsafe extern "win64" fn hook_load_packaged_library(name: *const u16, _reserved: u32) -> Handle {
    unsafe { hook_load_library_ex_w(name, std::ptr::null_mut(), 0) }
}

unsafe extern "win64" fn hook_get_proc_address(module: Handle, name: *const i8) -> usize {
    let func = if (name as usize) >> 16 == 0 {
        format!("ordinal#{}", name as usize)
    } else {
        // SAFETY: a name, not an ordinal.
        unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned()
    };
    if let Some(dll) = crate::hooks::pseudo_dll(module as usize) {
        return crate::thunks::resolve_hle(&dll, &func).unwrap_or_else(|| {
            // SAFETY: no preconditions.
            unsafe { SetLastError(ERROR_PROC_NOT_FOUND) };
            0
        });
    }
    if let Some(m) = module_by_handle(module as usize) {
        // Resolve through the same forwarder-aware path as import binding.
        // `MappedImage::export` intentionally excludes forwarder RVAs, which
        // are strings in the export directory rather than callable addresses.
        return title_export(&m.name, &func).unwrap_or_else(|| {
            // SAFETY: no preconditions.
            unsafe { SetLastError(ERROR_PROC_NOT_FOUND) };
            0
        });
    }
    // A title can receive a real host handle (for example from a delay-load
    // descriptor or GetModuleHandleEx(FROM_ADDRESS)). Apply the same offline
    // policy as static imports and never fall back to an unguarded export.
    if let Some(dll) = host_module_name(module) {
        if crate::netoff::enabled()
            && matches!(
                dll.as_str(),
                "ws2_32.dll" | "winhttp.dll" | "wininet.dll" | "iphlpapi.dll"
            )
        {
            return crate::thunks::resolve_hle(&dll, &func).unwrap_or_else(|| {
                unsafe { SetLastError(ERROR_PROC_NOT_FOUND) };
                0
            });
        }
        if let Some(addr) = import_override(&dll, &func) {
            return addr;
        }
    }
    type F = unsafe extern "win64" fn(Handle, *const i8) -> usize;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetProcAddress")) };
    unsafe { real(module, name) }
}

fn host_module_name(module: Handle) -> Option<String> {
    type F = unsafe extern "win64" fn(Handle, *mut u16, u32) -> u32;
    // SAFETY: the host export has this signature; `buf` holds 260 units.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetModuleFileNameW")) };
    let mut buf = [0u16; 260];
    let n = unsafe { real(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    (n > 0).then(|| module_file_name(&String::from_utf16_lossy(&buf[..n])))
}

/// The handle `GetModuleHandle(name)` gives the title, or `None` for the host's answer.
fn module_handle_for_title(name: Option<String>) -> Option<Handle> {
    let Some(name) = name else {
        return registry().main.map(|m| m.image.module);
    };
    let name = module_file_name(&name);
    if let Some(m) = find_module(&name) {
        return Some(m.image.module);
    }
    if classify_dll(&name) == DllClass::StrataHle {
        return crate::hooks::hook_load_library(&name).map(|h| h as Handle);
    }
    None
}

unsafe extern "win64" fn hook_get_module_handle_w(name: *const u16) -> Handle {
    if let Some(h) = module_handle_for_title(unsafe { wide_str(name) }) {
        return h;
    }
    type F = unsafe extern "win64" fn(*const u16) -> Handle;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetModuleHandleW")) };
    unsafe { real(name) }
}

unsafe extern "win64" fn hook_get_module_handle_a(name: *const i8) -> Handle {
    if let Some(h) = module_handle_for_title(unsafe { ansi_str(name) }) {
        return h;
    }
    type F = unsafe extern "win64" fn(*const i8) -> Handle;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetModuleHandleA")) };
    unsafe { real(name) }
}

/// # Safety
/// `out` is a valid pointer; `name` is what `flags` says it is.
unsafe fn module_handle_ex_for_title(
    flags: u32,
    name: Option<String>,
    addr: usize,
    out: *mut Handle,
) -> bool {
    let found = if flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS != 0 {
        registry()
            .modules
            .iter()
            .find(|m| m.contains(addr))
            .map(|m| m.image.module)
    } else if addr == 0 {
        module_handle_for_title(None)
    } else {
        module_handle_for_title(name)
    };
    match found {
        Some(h) if !out.is_null() => {
            unsafe { *out = h };
            true
        }
        _ => false,
    }
}

unsafe extern "win64" fn hook_get_module_handle_ex_w(
    flags: u32,
    name: *const u16,
    out: *mut Handle,
) -> i32 {
    let text = if flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS != 0 {
        None
    } else {
        unsafe { wide_str(name) }
    };
    if unsafe { module_handle_ex_for_title(flags, text, name as usize, out) } {
        return 1;
    }
    type F = unsafe extern "win64" fn(u32, *const u16, *mut Handle) -> i32;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetModuleHandleExW")) };
    unsafe { real(flags, name, out) }
}

unsafe extern "win64" fn hook_get_module_handle_ex_a(
    flags: u32,
    name: *const i8,
    out: *mut Handle,
) -> i32 {
    let text = if flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS != 0 {
        None
    } else {
        unsafe { ansi_str(name) }
    };
    if unsafe { module_handle_ex_for_title(flags, text, name as usize, out) } {
        return 1;
    }
    type F = unsafe extern "win64" fn(u32, *const i8, *mut Handle) -> i32;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetModuleHandleExA")) };
    unsafe { real(flags, name, out) }
}

/// The original path of the title module `module` names (NULL: the executable).
fn title_module_path(module: Handle) -> Option<PathBuf> {
    let reg = registry();
    if module.is_null() {
        return reg.main.map(|m| m.path.clone());
    }
    reg.modules
        .iter()
        .find(|m| m.image.module == module)
        .map(|m| m.path.clone())
}

/// Copies `text` + NUL into `buf` as `GetModuleFileName` does.
///
/// # Safety
/// `buf` holds `size` units.
unsafe fn write_name<T: Copy + Default>(text: &[T], buf: *mut T, size: u32) -> u32 {
    if buf.is_null() || size == 0 {
        unsafe { SetLastError(ERROR_INSUFFICIENT_BUFFER) };
        return 0;
    }
    let size = size as usize;
    let n = text.len().min(size - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), buf, n);
        *buf.add(n) = T::default();
    }
    if text.len() >= size {
        unsafe { SetLastError(ERROR_INSUFFICIENT_BUFFER) };
        return size as u32;
    }
    n as u32
}

unsafe extern "win64" fn hook_get_module_file_name_w(
    module: Handle,
    buf: *mut u16,
    size: u32,
) -> u32 {
    if let Some(path) = title_module_path(module) {
        let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        return unsafe { write_name(&wide, buf, size) };
    }
    type F = unsafe extern "win64" fn(Handle, *mut u16, u32) -> u32;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetModuleFileNameW")) };
    unsafe { real(module, buf, size) }
}

unsafe extern "win64" fn hook_get_module_file_name_a(
    module: Handle,
    buf: *mut i8,
    size: u32,
) -> u32 {
    if let Some(path) = title_module_path(module) {
        let text: Vec<i8> = path.to_string_lossy().bytes().map(|b| b as i8).collect();
        return unsafe { write_name(&text, buf, size) };
    }
    type F = unsafe extern "win64" fn(Handle, *mut i8, u32) -> u32;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetModuleFileNameA")) };
    unsafe { real(module, buf, size) }
}

unsafe extern "win64" fn hook_free_library(module: Handle) -> i32 {
    if crate::hooks::pseudo_dll(module as usize).is_some() {
        return 1;
    }
    if let Some(m) = module_by_handle(module as usize) {
        // An unloaded module is unregistered and unmapped, so a stale handle
        // reaches the host below, which rejects it.
        if release_module(m) {
            return 1;
        }
        // SAFETY: no preconditions.
        unsafe { SetLastError(ERROR_MOD_NOT_FOUND) };
        return 0;
    }
    type F = unsafe extern "win64" fn(Handle) -> i32;
    // SAFETY: the host export has this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FreeLibrary")) };
    unsafe { real(module) }
}

fn is_kernel_family(dll: &str) -> bool {
    let d = dll.to_ascii_lowercase();
    d.starts_with("kernel32")
        || d.starts_with("kernelx")
        || d.starts_with("kernelbase")
        || d.starts_with("api-ms-win-core-libraryloader-")
        || d.starts_with("api-ms-win-core-processthreads-")
        || d.starts_with("api-ms-win-core-kernel32-legacy-")
}

fn is_crt_family(dll: &str) -> bool {
    let d = dll.to_ascii_lowercase();
    d.starts_with("ucrtbase") || d.starts_with("api-ms-win-crt-runtime-") || d.starts_with("msvcrt")
}

/// Strata's replacement for a host export, if it has one.
pub fn import_override(dll: &str, func: &str) -> Option<usize> {
    if let Some(f) = crate::files::file_override(dll, func) {
        return Some(f);
    }
    if let Some(f) = crate::title_window::resolve(dll, func) {
        return Some(f);
    }
    let dll_lower = dll.to_ascii_lowercase();
    if let Some(f) = crate::kernelx_compat::resolve(&dll_lower, func) {
        return Some(f);
    }
    if let Some(f) = crate::kernelx_compat::resolve_registry(&dll_lower, func) {
        return Some(f);
    }
    if let Some(f) = crate::mfplat::resolve(&dll_lower, func) {
        return Some(f);
    }
    if matches!(dll_lower.as_str(), "xaudio2_9.dll" | "xaudio2_9redist.dll")
        && matches!(
            func,
            "XAudio2Create"
                | "ordinal#1"
                | "#1"
                | "XAudio2CreateWithVersionInfo"
                | "XAudio2CreateWithSharedContexts"
        )
    {
        return crate::thunks::resolve_hle("xaudio2_9.dll", "XAudio2Create");
    }
    let f: usize = if is_kernel_family(dll) {
        match func {
            "LoadLibraryA" => hook_load_library_a as *const () as usize,
            "LoadLibraryW" => hook_load_library_w as *const () as usize,
            "LoadLibraryExA" => hook_load_library_ex_a as *const () as usize,
            "LoadLibraryExW" => hook_load_library_ex_w as *const () as usize,
            "LoadPackagedLibrary" => hook_load_packaged_library as *const () as usize,
            "GetProcAddress" => hook_get_proc_address as *const () as usize,
            "GetModuleHandleA" => hook_get_module_handle_a as *const () as usize,
            "GetModuleHandleW" => hook_get_module_handle_w as *const () as usize,
            "GetModuleHandleExA" => hook_get_module_handle_ex_a as *const () as usize,
            "GetModuleHandleExW" => hook_get_module_handle_ex_w as *const () as usize,
            "GetModuleFileNameA" => hook_get_module_file_name_a as *const () as usize,
            "GetModuleFileNameW" => hook_get_module_file_name_w as *const () as usize,
            "FreeLibrary" => hook_free_library as *const () as usize,
            "ExitProcess" => hook_exit_process as *const () as usize,
            "TerminateProcess" => hook_terminate_process as *const () as usize,
            "CreateThread" => hook_create_thread as *const () as usize,
            #[cfg(windows)]
            "SetThreadPriority" => crate::threads::hook_set_thread_priority as *const () as usize,
            #[cfg(windows)]
            "SetProcessPriorityBoost" => {
                crate::threads::hook_set_process_priority_boost as *const () as usize
            }
            #[cfg(windows)]
            "SetThreadPriorityBoost" => {
                crate::threads::hook_set_thread_priority_boost as *const () as usize
            }
            "SetUnhandledExceptionFilter" => {
                crate::crash::hook_set_unhandled_exception_filter as *const () as usize
            }
            "OutputDebugStringA" => crate::crash::hook_output_debug_string_a as *const () as usize,
            "OutputDebugStringW" => crate::crash::hook_output_debug_string_w as *const () as usize,
            _ => return None,
        }
    } else if dll
        .to_ascii_lowercase()
        .starts_with("api-ms-win-core-errorhandling-")
        || dll
            .to_ascii_lowercase()
            .starts_with("api-ms-win-core-debug-")
    {
        // Strata's crash reporter must stay the top-level filter, and the
        // title's debug output is where its assertion text goes.
        match func {
            "SetUnhandledExceptionFilter" => {
                crate::crash::hook_set_unhandled_exception_filter as *const () as usize
            }
            "OutputDebugStringA" => crate::crash::hook_output_debug_string_a as *const () as usize,
            "OutputDebugStringW" => crate::crash::hook_output_debug_string_w as *const () as usize,
            _ => return None,
        }
    } else if is_crt_family(dll) {
        match func {
            "exit" | "_exit" | "_Exit" | "quick_exit" => hook_crt_exit as *const () as usize,
            "abort" => hook_crt_abort as *const () as usize,
            "terminate" => hook_crt_terminate as *const () as usize,
            "_invalid_parameter_noinfo_noreturn" => {
                hook_invalid_parameter_noreturn as *const () as usize
            }
            "_beginthreadex" => hook_begin_thread_ex as *const () as usize,
            "_beginthread" => hook_begin_thread as *const () as usize,
            "_register_thread_local_exe_atexit_callback" => {
                hook_register_tl_atexit_noop as *const () as usize
            }
            _ => return None,
        }
    } else {
        return None;
    };
    Some(f)
}

unsafe extern "C" fn hook_register_tl_atexit_noop(_cb: *const c_void) {}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn console_threads_flush_denormals() {
        let halves = || {
            let mut v = std::hint::black_box(f32::MIN_POSITIVE);
            v *= std::hint::black_box(0.5);
            std::hint::black_box(v)
        };
        let (host, title) = std::thread::spawn(move || {
            let host = halves();
            super::console_float_mode();
            (host, halves())
        })
        .join()
        .unwrap();
        assert!(host > 0.0 && title == 0.0, "{host:e} {title:e}");
    }

    #[test]
    fn pending_exports_resolve_forwarders_and_reject_cycles() {
        fn export(name: &str, ordinal: u32, rva: u32, forwarder: Option<&str>) -> ExportFunc {
            ExportFunc {
                name: name.into(),
                ordinal,
                rva,
                forwarder: forwarder.map(str::to_owned),
            }
        }
        let a = "strata_forward_test_a.dll";
        let b = "strata_forward_test_b.dll";
        {
            let mut reg = registry();
            reg.pending.push((
                a.into(),
                0x10000,
                vec![
                    export("Entry", 1, 0, Some("strata_forward_test_b.#7")),
                    export("Cycle", 2, 0, Some("strata_forward_test_b.Cycle")),
                    export("MultiHop", 3, 0, Some("strata_forward_test_b.Next")),
                    export("Invalid", 4, 0, Some("not-a-forwarder")),
                ],
            ));
            reg.pending.push((
                b.into(),
                0x20000,
                vec![
                    export("", 7, 0x123, None),
                    export("Cycle", 8, 0, Some("strata_forward_test_a.Cycle")),
                    export("Next", 9, 0, Some("strata_forward_test_b.#7")),
                ],
            ));
        }
        let resolved = title_export(a, "Entry");
        let cycle = title_export(a, "Cycle");
        let missing = title_export(a, "Missing");
        let multihop = title_export(a, "MultiHop");
        let invalid = title_export(a, "Invalid");
        let ordinal = title_export(b, "ordinal#7");
        registry()
            .pending
            .retain(|(name, ..)| name != a && name != b);
        assert_eq!(resolved, Some(0x20123));
        assert_eq!(cycle, None);
        assert_eq!(missing, None);
        assert_eq!(multihop, Some(0x20123));
        assert_eq!(ordinal, Some(0x20123));
        assert_eq!(invalid, None);
        assert_eq!(
            resolve_export_from_list(usize::MAX, &[export("Bad", 1, 1, None)], "Bad"),
            None
        );
    }

    #[test]
    fn module_names_normalise_like_the_windows_loader() {
        assert_eq!(module_file_name(r"C:\Game\Bink2W64"), "bink2w64.dll");
        assert_eq!(module_file_name("XboxBvhBuilder.DLL"), "xboxbvhbuilder.dll");
        assert_eq!(module_file_name("game.exe"), "game.exe");
    }

    #[test]
    fn overrides_cover_loader_thread_exit_and_file_calls() {
        for (dll, func) in [
            ("kernel32.dll", "LoadLibraryExW"),
            ("KERNELX.dll", "GetModuleHandleW"),
            ("api-ms-win-core-libraryloader-l1-2-0.dll", "GetProcAddress"),
            ("api-ms-win-core-processthreads-l1-1-3.dll", "CreateThread"),
            ("api-ms-win-crt-runtime-l1-1-0.dll", "exit"),
            ("ucrtbase.dll", "_beginthreadex"),
            ("kernel32.dll", "CreateFileW"),
        ] {
            assert!(import_override(dll, func).is_some(), "{dll}!{func}");
        }
        assert_eq!(import_override("user32.dll", "LoadLibraryW"), None);
        assert_eq!(import_override("kernel32.dll", "Sleep"), None);
        assert!(import_override("advapi32.dll", "RegQueryValueExW").is_some());
        assert!(import_override("api-ms-win-core-registry-l1-1-0.dll", "RegOpenKeyExW").is_some());
        assert!(
            import_override("ucrtbase.dll", "_register_thread_local_exe_atexit_callback").is_some()
        );
    }

    #[test]
    fn overrides_route_virtual_memory_hooks_across_kernel_dlls() {
        let dlls = [
            "kernel32.dll",
            "kernelbase.dll",
            "kernelx.dll",
            "api-ms-win-core-memory-l1-1-0.dll",
            "api-ms-win-core-memory-l1-1-6.dll",
        ];
        let funcs = [
            "VirtualAlloc",
            "VirtualAllocFromApp",
            "VirtualAllocEx",
            "VirtualAlloc2",
            "VirtualAlloc2FromApp",
            "VirtualFree",
            "VirtualFreeEx",
            "VirtualProtect",
            "VirtualProtectFromApp",
        ];
        for dll in dlls {
            for func in funcs {
                assert!(import_override(dll, func).is_some(), "{dll}!{func}");
                assert!(
                    matches!(
                        crate::loader::resolve_without_title(dll, func),
                        crate::loader::Resolution::Hle(_)
                    ),
                    "{dll}!{func} should resolve to HLE"
                );
            }
        }
        assert_eq!(import_override("kernel32.dll", "Sleep"), None);
        assert!(import_override("advapi32.dll", "RegQueryValueExW").is_some());
        assert!(import_override("api-ms-win-core-registry-l1-1-0.dll", "RegOpenKeyExW").is_some());
        assert!(
            import_override("ucrtbase.dll", "_register_thread_local_exe_atexit_callback").is_some()
        );
    }

    #[test]
    fn pseudo_handles_answer_get_proc_address() {
        let h = unsafe { hook_load_library_a(c"xmem.dll".as_ptr()) };
        assert!(!h.is_null());
        let p = unsafe { hook_get_proc_address(h, c"XMemIsToolsMemAvailable".as_ptr()) };
        assert_eq!(
            Some(p),
            crate::thunks::resolve_hle("xmem.dll", "XMemIsToolsMemAvailable")
        );
        assert_eq!(
            unsafe { hook_get_proc_address(h, c"NoSuchThing".as_ptr()) },
            0
        );
        assert_eq!(unsafe { hook_free_library(h) }, 1);
    }

    #[test]
    fn offline_dynamic_resolution_guards_real_and_delay_loaded_handles() {
        crate::netoff::OFFLINE_HERE.with(|v| v.set(Some(true)));
        // Obtain a real handle directly, as may happen through another host API.
        type Load = unsafe extern "win64" fn(*const i8) -> Handle;
        let load: Load = unsafe {
            std::mem::transmute(crate::loader::host_export("kernel32.dll", "LoadLibraryA"))
        };
        let host = unsafe { load(c"ws2_32.dll".as_ptr()) };
        assert!(!host.is_null());
        let guarded = unsafe { hook_get_proc_address(host, c"connect".as_ptr()) };
        assert_eq!(
            Some(guarded),
            crate::thunks::resolve_hle("ws2_32.dll", "connect")
        );
        assert_ne!(guarded, crate::loader::host_export("ws2_32.dll", "connect"));
        assert_eq!(
            unsafe { hook_get_proc_address(host, c"WSAEventSelect".as_ptr()) },
            0
        );
        let ordinal = unsafe { hook_get_proc_address(host, 4usize as *const i8) };
        assert_eq!(ordinal, guarded);
        let pseudo = crate::loader::HostResolver
            .module_handle("ws2_32.dll")
            .unwrap();
        assert_eq!(
            crate::hooks::pseudo_dll(pseudo).as_deref(),
            Some("ws2_32.dll")
        );
        assert_eq!(
            unsafe { hook_get_proc_address(pseudo as Handle, c"connect".as_ptr()) },
            guarded
        );
        crate::netoff::OFFLINE_HERE.with(|v| v.set(None));
    }

    #[test]
    fn host_libraries_still_reach_the_host_with_overrides() {
        let k32 = unsafe { hook_load_library_a(c"kernel32.dll".as_ptr()) };
        assert!(!k32.is_null());
        let create = unsafe { hook_get_proc_address(k32, c"CreateFileW".as_ptr()) };
        assert_eq!(
            Some(create),
            crate::files::file_override("kernel32.dll", "CreateFileW")
        );
        let sleep = unsafe { hook_get_proc_address(k32, c"Sleep".as_ptr()) };
        assert_eq!(sleep, crate::loader::host_export("kernel32.dll", "Sleep"));
    }

    #[test]
    fn thread_hook_runs_the_routine_and_returns_its_code() {
        unsafe extern "win64" fn routine(p: *mut c_void) -> u32 {
            p as u32 + 1
        }
        let mut tid = 0;
        let h = unsafe {
            hook_create_thread(
                std::ptr::null_mut(),
                0,
                Some(routine),
                41 as *mut c_void,
                0,
                &mut tid,
            )
        };
        assert!(!h.is_null());
        let mut code = 0;
        unsafe {
            WaitForSingleObject(h, INFINITE);
            GetExitCodeThread(h, &mut code);
            CloseHandle(h);
        }
        assert_eq!(code, 42);
    }

    /// A DLL whose `DllMain` counts calls per reason in `.data` and returns
    /// `ret`; exports `Probe` (returns the process-attach count). Optionally
    /// imports `import.0!import.1`.
    fn lifecycle_dll(name: &str, ret: u8, import: Option<(&str, &str)>) -> Vec<u8> {
        use crate::testpe::{DATA, RDATA, TEXT, TestPe, at, rel};
        let mut pe = TestPe {
            dll: true,
            dll_name: name.into(),
            ..Default::default()
        };
        at(&mut pe.text, 0x00, &[0x89, 0xD2, 0x48, 0x8D, 0x05]);
        at(&mut pe.text, 0x05, &rel(TEXT + 2, 7, DATA));
        at(
            &mut pe.text,
            0x09,
            &[0xFF, 0x04, 0x90, 0xB8, ret, 0x00, 0x00, 0x00, 0xC3],
        );
        at(&mut pe.text, 0x20, &[0x8B, 0x05]);
        at(&mut pe.text, 0x22, &rel(TEXT + 0x20, 6, DATA + 4));
        at(&mut pe.text, 0x26, &[0xC3]);
        at(&mut pe.data, 0, &[0; 16]);
        if let Some((dll, func)) = import {
            let desc = [RDATA + 0x40, 0, 0, RDATA + 0x80, RDATA + 0x60]
                .map(u32::to_le_bytes)
                .concat();
            at(&mut pe.rdata, 0, &desc);
            for table in [0x40, 0x60] {
                at(
                    &mut pe.rdata,
                    table,
                    &[u64::from(RDATA + 0xC0), 0].map(u64::to_le_bytes).concat(),
                );
            }
            at(&mut pe.rdata, 0x80, format!("{dll}\0").as_bytes());
            at(&mut pe.rdata, 0xC2, format!("{func}\0").as_bytes());
            at(&mut pe.rdata, 0xFF, &[0]);
            pe.dirs = vec![(1, RDATA, 40)];
        }
        pe.exports = vec![("Probe".into(), TEXT + 0x20)];
        pe.build()
    }

    #[test]
    fn title_dll_search_uses_ordered_directories_and_skips_missing_ones() {
        let root = std::env::temp_dir().join(format!("strata-title-search-{}", std::process::id()));
        let extra = root.join("extra");
        let game = root.join("game");
        std::fs::create_dir_all(&extra).unwrap();
        std::fs::create_dir_all(&game).unwrap();
        std::fs::write(game.join("Example.DLL"), b"game").unwrap();
        let dirs = vec![root.join("missing"), extra.clone(), game.clone()];
        assert_eq!(
            find_title_dll(&dirs, "example.dll"),
            Some(game.join("Example.DLL"))
        );
        std::fs::write(extra.join("example.dll"), b"override").unwrap();
        assert_eq!(
            find_title_dll(&dirs, "example.dll"),
            Some(extra.join("example.dll"))
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn title_dll_references_unload_and_failed_attach_rolls_back() {
        static SERIAL: Mutex<()> = Mutex::new(());
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _policy = crate::stubs::policy_lock(UnimplementedPolicy::ReturnNotImpl);
        let dir = std::env::temp_dir().join(format!("strata-title-life-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = "strata_life_a.dll";
        let b = "strata_life_b.dll";
        let c = "strata_life_c.dll";
        std::fs::write(dir.join(a), lifecycle_dll(a, 1, None)).unwrap();
        std::fs::write(dir.join(b), lifecycle_dll(b, 1, Some((c, "Probe")))).unwrap();
        std::fs::write(dir.join(c), lifecycle_dll(c, 0, None)).unwrap();
        let saved = std::mem::replace(&mut registry().search_dirs, vec![dir.clone()]);

        let probe = |h: Handle| {
            let p = unsafe { hook_get_proc_address(h, c"Probe".as_ptr()) };
            assert_ne!(p, 0);
            let f: unsafe extern "win64" fn() -> u32 = unsafe { std::mem::transmute(p) };
            unsafe { f() }
        };

        // Two loads, one attach; the module stays until the last free.
        let h1 = load_library_for_title(a, 0)
            .expect("title dll")
            .cast::<c_void>();
        assert!(!h1.is_null());
        let h2 = load_library_for_title(a, 0).unwrap();
        assert_eq!(h1, h2);
        assert_eq!(probe(h1), 1);
        assert_eq!(find_module(a).unwrap().ref_count.load(Ordering::SeqCst), 2);
        assert_eq!(unsafe { hook_free_library(h1) }, 1);
        assert!(find_module(a).is_some_and(|m| m.image.is_attached()));
        assert_eq!(unsafe { hook_free_library(h1) }, 1);
        assert!(find_module(a).is_none(), "released at zero references");

        // A reload maps the image afresh (its .data starts over).
        let h3 = load_library_for_title(a, 0).unwrap();
        assert!(!h3.is_null());
        assert_eq!(probe(h3), 1);
        assert_eq!(unsafe { hook_free_library(h3) }, 1);
        assert!(find_module(a).is_none());

        // b imports from c, whose DllMain fails: the whole load fails and
        // neither is left registered or queued half-initialized.
        let hb = load_library_for_title(b, 0).unwrap();
        let err = std::io::Error::last_os_error().raw_os_error();
        assert!(hb.is_null());
        assert_eq!(err, Some(ERROR_DLL_INIT_FAILED as i32));
        assert!(find_module(b).is_none());
        assert!(find_module(c).is_none());
        assert!(registry().unattached.is_empty());

        registry().search_dirs = saved;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exit_grace_and_timeout_parse() {
        use std::time::Duration;
        assert_eq!(parse_ms(Some("250")), Some(Duration::from_millis(250)));
        assert_eq!(parse_ms(Some(" 7 ")), Some(Duration::from_millis(7)));
        assert_eq!(parse_ms(Some("abc")), None);
        assert_eq!(parse_ms(Some("-1")), None);
        assert_eq!(parse_ms(None), None);
    }

    #[test]
    fn grace_expiry_is_inclusive_and_exit_request_is_sticky() {
        use std::time::Duration;
        let g = Duration::from_millis(100);
        assert!(!grace_expired(Duration::from_millis(99), g));
        assert!(grace_expired(Duration::from_millis(100), g));
        assert!(grace_expired(Duration::from_secs(9), g));
        // The first request fixes the timestamp; later ones do not move it.
        EXIT_REQUESTED_AT.store(0, Ordering::SeqCst);
        assert!(exit_requested_for().is_none());
        request_exit(3);
        let first = EXIT_REQUESTED_AT.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(5));
        request_exit(4);
        assert_eq!(EXIT_REQUESTED_AT.load(Ordering::SeqCst), first);
        assert!(exit_requested_for().is_some());
        EXIT_REQUESTED_AT.store(0, Ordering::SeqCst);
        EXIT_REQUESTED.store(false, Ordering::SeqCst);
    }
}
