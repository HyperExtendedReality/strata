use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use strata_gpu::{pipeline_usage, present::write_atomic, runner::ComputeRunner};

const MAX_INPUT_BYTES: u64 = 64 * 1024 * 1024;
const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(60);
/// Default warm batch size (bumped from 40 to 400 with BELOW_NORMAL worker priority, Item #56).
pub const WARM_BATCH_SIZE: usize = 400;
const CHECKPOINT_JOBS: usize = WARM_BATCH_SIZE;
const STALLED_EXIT_CODE: i32 = 124;
const INFLIGHT_MARKER_FILE: &str = "prebuild-inflight.txt";
const COMPILER_VERSION_FILE: &str = "translator-version.txt";
/// File recording the build version that last warmed a cache directory (`warm --check`, Item 7.3).
/// Set by `supervise` when every job compiled within budget.
static WARM_COMPLETE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub const LAST_BUILD_FILE: &str = "last-build.txt";
pub const ADAPTER_KEY_FILE: &str = "adapter-key.txt";
pub const SETTINGS_HASH_FILE: &str = "warm-settings-hash.txt";

/// Cache freshness status returned by `warm --check` (Item 7.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheFreshness {
    Warm,
    Stale { recorded: String, current: String },
    Missing,
}

impl CacheFreshness {
    pub fn is_warm(&self) -> bool {
        matches!(self, Self::Warm)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Warm => "CACHE WARM",
            Self::Stale { .. } => "CACHE STALE",
            Self::Missing => "CACHE MISSING",
        }
    }
}

/// Checks whether `cache_dir/last-build.txt` matches `current_build` (Item 7.3).
pub fn check_cache_freshness(cache_dir: &Path, current_build: &str) -> CacheFreshness {
    let path = cache_dir.join(LAST_BUILD_FILE);
    match fs::read_to_string(&path) {
        Ok(recorded) => {
            let rec = recorded.trim();
            let cur = current_build.trim();
            if rec == cur {
                CacheFreshness::Warm
            } else {
                CacheFreshness::Stale {
                    recorded: rec.to_string(),
                    current: cur.to_string(),
                }
            }
        }
        Err(_) => CacheFreshness::Missing,
    }
}

/// Records `current_build` into `cache_dir/last-build.txt` after warming completes (Item 7.3).
pub fn write_last_build(cache_dir: &Path, current_build: &str) -> io::Result<()> {
    fs::create_dir_all(cache_dir)?;
    fs::write(
        cache_dir.join(LAST_BUILD_FILE),
        format!("{}\n", current_build.trim()),
    )
}

/// Deterministic fingerprint of the translator version, translator source hash,
/// and all effective shader translation settings (`strata_shader::cache`).
pub fn current_warm_settings_hash() -> String {
    format!("{:016x}", strata_shader::cache::hash_rdna2(&[]))
}

/// Records `current_build` into `cache_dir/last-build.txt`, plus optional
/// GPU/driver identity (`adapter-key.txt`) and effective shader settings hash
/// (`warm-settings-hash.txt`).
pub fn write_warm_stamp(
    cache_dir: &Path,
    current_build: &str,
    adapter_key: Option<&str>,
    settings_hash: &str,
) -> io::Result<()> {
    write_last_build(cache_dir, current_build)?;
    if let Some(adapter) = adapter_key.map(str::trim).filter(|s| !s.is_empty()) {
        fs::write(cache_dir.join(ADAPTER_KEY_FILE), format!("{adapter}\n"))?;
    }
    fs::write(
        cache_dir.join(SETTINGS_HASH_FILE),
        format!("{}\n", settings_hash.trim()),
    )
}

/// Fast O(1) freshness check for `warm --if-needed` / `--check`: verifies
/// `last-build.txt`, pipeline cache file existence, `translator-version.txt`,
/// and (when supplied) GPU/driver identity (`adapter-key.txt`) and effective
/// shader settings hash (`warm-settings-hash.txt`).
pub fn is_warm_up_to_date_for(
    cache_dir: &Path,
    cache: &Path,
    current_build: &str,
    expected_adapter: Option<&str>,
    expected_settings: Option<&str>,
) -> bool {
    if !check_cache_freshness(cache_dir, current_build).is_warm() {
        return false;
    }
    if !cache.is_file() {
        return false;
    }
    let current_compiler = strata_shader::cache::COMPILER_VERSION.to_string();
    if !fs::read_to_string(cache_dir.join(COMPILER_VERSION_FILE))
        .ok()
        .is_some_and(|v| v.trim() == current_compiler)
    {
        return false;
    }
    if let Some(adapter) = expected_adapter.map(str::trim).filter(|s| !s.is_empty())
        && !fs::read_to_string(cache_dir.join(ADAPTER_KEY_FILE))
            .ok()
            .is_some_and(|v| v.trim() == adapter)
    {
        return false;
    }
    if let Some(settings) = expected_settings.map(str::trim).filter(|s| !s.is_empty())
        && !fs::read_to_string(cache_dir.join(SETTINGS_HASH_FILE))
            .ok()
            .is_some_and(|v| v.trim() == settings)
    {
        return false;
    }
    true
}

/// Fast O(1) freshness check for `warm --if-needed`: returns `true` when
/// `last-build.txt` matches `current_build`, `translator-version.txt` matches
/// `strata_shader::cache::COMPILER_VERSION`, the pipeline cache file exists,
/// and (if recorded on disk) `warm-settings-hash.txt` matches current effective settings.
pub fn is_warm_up_to_date(cache_dir: &Path, cache: &Path, current_build: &str) -> bool {
    let settings_path = cache_dir.join(SETTINGS_HASH_FILE);
    let current_settings = current_warm_settings_hash();
    let expected_settings = if settings_path.is_file() {
        Some(current_settings.as_str())
    } else {
        None
    };
    is_warm_up_to_date_for(cache_dir, cache, current_build, None, expected_settings)
}

/// Returns true when shader warming is explicitly bypassed via `STRATA_WARM=0`.
pub fn is_warm_disabled() -> bool {
    std::env::var("STRATA_WARM")
        .map(|v| matches!(v.trim(), "0" | "false" | "FALSE" | "off" | "OFF"))
        .unwrap_or(false)
}

/// Only crashed or stalled (hung) pipelines are permanently excluded from warming;
/// ordinary compilation errors (`Status::Failed`) remain eligible for retry.
fn is_permanently_excluded(status: Status) -> bool {
    matches!(status, Status::Crashed | Status::Stalled)
}

pub const USAGE: &str = "Usage: strata-cli warm <cache-dir> [pipeline-cache-file] [--check] [--if-needed] [--manifest FILE] [--full|--mesh-only] [--giants-only [--floor-mb N]] [--budget-secs N] [--stall-secs N] [--retry-failed] [--progress-json] [--rest]";

#[derive(Debug, Serialize, Deserialize)]
struct Job {
    path: PathBuf,
    id: u64,
}

#[derive(Serialize, Deserialize)]
struct Work {
    cache: PathBuf,
    jobs: Vec<Job>,
    stall_timeout: Duration,
    progress_json: bool,
    retry_failed: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum Status {
    Compiled,
    Failed,
    Crashed,
    Stalled,
}

#[derive(Default, Serialize, Deserialize)]
struct Progress {
    adapter: String,
    jobs: BTreeMap<u64, Status>,
}

#[derive(Serialize, Deserialize)]
struct Active {
    adapter: String,
    job: u64,
}

pub fn command() -> Result<(), String> {
    if is_warm_disabled() {
        println!("strata-cli warm: bypassed (STRATA_WARM=0)");
        return Ok(());
    }
    let mut args = std::env::args_os().skip(2).peekable();
    let dir = PathBuf::from(args.next().ok_or(USAGE)?);
    let mut cache = dir.join("pipelines.bin");
    if args
        .peek()
        .is_some_and(|a| !a.to_string_lossy().starts_with('-'))
    {
        cache = args.next().unwrap().into();
    }
    let mut manifest = None;
    let mut mesh_only = false;
    let mut giants_only = false;
    let mut floor_mb = None;
    let mut budget = Duration::from_secs(20 * 60);
    let mut stall_timeout = Duration::from_secs(120);
    let mut retry_failed = false;
    let mut progress_json = false;
    let mut rest_mode = false;
    let mut check_only = false;
    let mut if_needed = false;
    while let Some(flag) = args.next() {
        let flag = flag.to_str().ok_or(USAGE)?;
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match flag {
            "--check" => check_only = true,
            "--if-needed" => if_needed = true,
            "--manifest" => manifest = Some(PathBuf::from(value()?)),
            "--full" => mesh_only = false,
            "--mesh-only" => mesh_only = true,
            "--giants-only" => giants_only = true,
            "--floor-mb" => floor_mb = Some(positive_integer(value()?.to_str(), flag)?),
            "--budget-secs" => {
                budget = Duration::from_secs(positive_integer(value()?.to_str(), flag)?)
            }
            "--stall-secs" => {
                stall_timeout = Duration::from_secs(positive_integer(value()?.to_str(), flag)?)
            }
            "--retry-failed" => retry_failed = true,
            "--progress-json" => progress_json = true,
            "--rest" => rest_mode = true,
            _ => return Err(format!("unknown warm option {flag}")),
        }
    }
    if check_only {
        let current_build = env!("CARGO_PKG_VERSION");
        let status = check_cache_freshness(&dir, current_build);
        let settings_hash = current_warm_settings_hash();
        let current_adapter = ComputeRunner::new().ok().map(|r| r.adapter_cache_key());
        let fully_warm = status.is_warm()
            && is_warm_up_to_date_for(
                &dir,
                &cache,
                current_build,
                current_adapter.as_deref(),
                Some(&settings_hash),
            );
        if fully_warm {
            println!("{}", CacheFreshness::Warm.label());
            return Ok(());
        }
        let label = if status.is_warm() {
            "CACHE STALE"
        } else {
            status.label()
        };
        println!("{label}");
        return Err(format!(
            "cache not warm for build {current_build} (status={status:?}, adapter={current_adapter:?}, settings={settings_hash})"
        ));
    }
    if if_needed {
        let current_adapter = ComputeRunner::new().ok().map(|r| r.adapter_cache_key());
        let settings_hash = current_warm_settings_hash();
        if is_warm_up_to_date_for(
            &dir,
            &cache,
            env!("CARGO_PKG_VERSION"),
            current_adapter.as_deref(),
            Some(&settings_hash),
        ) {
            println!("strata-cli warm --if-needed: cache is already warm (skipped)");
            return Ok(());
        }
    }
    if rest_mode && !is_on_ac_power() {
        println!("strata-cli warm --rest: paused (running on battery power)");
        return Ok(());
    }
    if floor_mb.is_some() && !giants_only {
        return Err("--floor-mb requires --giants-only".into());
    }
    let floor = if giants_only {
        floor_mb
            .unwrap_or(1)
            .checked_mul(1024 * 1024)
            .ok_or("--floor-mb is too large")?
    } else {
        0
    };
    let jobs = find_jobs(&dir, manifest.as_deref(), mesh_only, floor)?;
    if jobs.is_empty() {
        return Err("no matching pipeline recipes or compute SPIR-V files".into());
    }

    if let Some(parent) = cache.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    if let Err(e) = purge_cache_on_version_mismatch(&dir, &cache) {
        eprintln!("[WARN] version-mismatch cache check failed: {e}");
    }
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(sidecar(&cache, "lock"))
        .map_err(|e| e.to_string())?;
    lock.try_lock()
        .map_err(|e| format!("cannot lock {}: {e}", cache.display()))?;
    let result = supervise(
        Work {
            cache: cache.clone(),
            jobs,
            stall_timeout,
            progress_json,
            retry_failed,
        },
        budget,
    );
    let _ = fs::remove_file(sidecar(&cache, "request.json"));
    let _ = fs::remove_file(sidecar(&cache, "active.json"));
    // A completed (non-budget-limited) warm run stamps build, GPU/driver adapter,
    // and effective shader settings so `--check` and `--if-needed` stay accurate.
    if result.is_ok() && WARM_COMPLETE.load(std::sync::atomic::Ordering::Relaxed) {
        let adapter_key = load_progress(&sidecar(&cache, "progress.json"))
            .ok()
            .map(|p| p.adapter)
            .filter(|a| !a.is_empty());
        let settings_hash = current_warm_settings_hash();
        if let Err(e) = write_warm_stamp(
            &dir,
            env!("CARGO_PKG_VERSION"),
            adapter_key.as_deref(),
            &settings_hash,
        ) {
            eprintln!("[WARN] cannot record warm cache stamp: {e}");
        }
    }
    result
}

fn positive_integer(value: Option<&str>, flag: &str) -> Result<u64, String> {
    value
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("{flag} requires a positive integer"))
}

fn find_jobs(
    dir: &Path,
    manifest: Option<&Path>,
    mesh_only: bool,
    floor: u64,
) -> Result<Vec<Job>, String> {
    let paths = if let Some(manifest) = manifest {
        let names: Vec<PathBuf> = read_json(manifest)?;
        names.into_iter().map(|path| dir.join(path)).collect()
    } else {
        fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<io::Result<Vec<_>>>()
            .map_err(|e| e.to_string())?
    };
    let prefix = format!("v{}_", strata_shader::cache::COMPILER_VERSION);
    let mut paths: Vec<_> = paths;
    if manifest.is_none() {
        let ranks: BTreeMap<_, _> = pipeline_usage::warm_order(dir).into_iter().collect();
        paths.sort_by_cached_key(|path| {
            let rank = path
                .file_name()
                .and_then(|name| ranks.get(name.to_string_lossy().as_ref()))
                .copied()
                .unwrap_or(u64::MAX);
            (rank, path.clone())
        });
    }
    // Explicit manifests put startup-critical jobs first. Keep the first
    // occurrence of each path so duplicates cannot affect that priority.
    let mut seen_paths = BTreeSet::new();
    paths.retain(|path| seen_paths.insert(path.clone()));
    paths.retain(|path| match path.extension().and_then(|ext| ext.to_str()) {
        Some("spv") => {
            manifest.is_some()
                || path
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with(&prefix))
        }
        Some("json") => !path.file_name().is_some_and(|n| {
            n == pipeline_usage::WARM_ORDER_FILE || n.to_string_lossy().contains(".warm.")
        }),
        _ => false,
    });
    let mut ids = BTreeSet::new();
    let mut jobs = Vec::new();
    for path in paths {
        let metadata = path
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !metadata.is_file() || metadata.len() < floor {
            continue;
        }
        let bytes = read_input(&path)?;
        if path.extension().is_some_and(|ext| ext == "json") {
            let mesh = match pipeline_usage::recipe_is_mesh(&bytes) {
                Ok(mesh) => mesh,
                Err(_) if manifest.is_none() => continue,
                Err(error) => return Err(format!("{}: {error}", path.display())),
            };
            if mesh_only && !mesh {
                continue;
            }
        } else if mesh_only || !is_compute_spirv(&spirv_words(&bytes)) {
            continue;
        }
        let id = fingerprint(&path, &bytes);
        if ids.insert(id) {
            jobs.push(Job { path, id });
        }
    }
    Ok(jobs)
}

fn supervise(mut work: Work, budget: Duration) -> Result<(), String> {
    let start = Instant::now();
    let request = sidecar(&work.cache, "request.json");
    let active_file = sidecar(&work.cache, "active.json");
    let progress_file = sidecar(&work.cache, "progress.json");
    let mut timed_out = false;
    if work.progress_json {
        println!(
            "{}",
            serde_json::json!({"event": "start", "total": work.jobs.len()})
        );
    }
    loop {
        remove_if_exists(&active_file)?;
        save_json(&request, &work)?;
        let mut command = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
        command
            .arg("__warm-worker")
            .arg(&request)
            .stdin(Stdio::null());
        #[cfg(windows)]
        let worker_job = windows_job::Job::new(&mut command)
            .map_err(|e| format!("could not create warm-up worker job: {e}"))?;
        let mut child = command
            .spawn()
            .map_err(|e| format!("could not start warm-up worker: {e}"))?;
        #[cfg(windows)]
        if let Err(error) = worker_job.attach(&child) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("could not attach warm-up worker to job: {error}"));
        }
        let exit = loop {
            if let Some(exit) = child.try_wait().map_err(|e| e.to_string())? {
                break Some(exit);
            }
            let remaining = budget.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                let _ = child.kill();
                child.wait().map_err(|e| e.to_string())?;
                break None;
            }
            std::thread::sleep(remaining.min(Duration::from_millis(50)));
        };
        let Some(exit) = exit else {
            timed_out = true;
            break;
        };
        if exit.success() {
            break;
        }
        if exit.code() == Some(1) {
            return Err("pipeline warm-up worker reported an error".into());
        }
        let active: Active = read_json(&active_file)
            .map_err(|_| format!("pipeline worker exited outside compilation ({exit})"))?;
        let mut progress = load_progress(&progress_file)?;
        if progress.adapter != active.adapter || !work.jobs.iter().any(|job| job.id == active.job) {
            return Err(format!(
                "pipeline worker exited outside the recorded compilation ({exit})"
            ));
        }
        let (status, reason) = if exit.code() == Some(STALLED_EXIT_CODE) {
            (Status::Stalled, "timed out")
        } else {
            (Status::Crashed, "crashed")
        };
        let previous = progress.jobs.insert(active.job, status);
        if matches!(previous, Some(Status::Stalled | Status::Crashed)) {
            return Err(format!("pipeline worker {reason} retrying an isolated job"));
        }
        let job = work.jobs.iter().find(|job| job.id == active.job).unwrap();
        eprintln!(
            "[WARN] Pipeline worker {reason} compiling {} ({exit}). Skipping it.",
            job.path.display()
        );
        save_json(&progress_file, &progress)?;
        if work.progress_json {
            emit_job_progress(active.job, status);
        }
        work.retry_failed = false;
    }
    let progress = load_progress(&progress_file)?;
    let compiled = work
        .jobs
        .iter()
        .filter(|job| progress.jobs.get(&job.id) == Some(&Status::Compiled))
        .count();
    let failed = work
        .jobs
        .iter()
        .filter(|job| {
            matches!(
                progress.jobs.get(&job.id),
                Some(Status::Failed | Status::Crashed | Status::Stalled)
            )
        })
        .count();
    let remaining = work.jobs.len() - compiled - failed;
    if work.progress_json {
        println!(
            "{}",
            serde_json::json!({
                "event": "summary", "compiled": compiled, "failed": failed,
                "pending": remaining, "budget_exhausted": timed_out,
                "elapsed_seconds": start.elapsed().as_secs_f64(),
            })
        );
    } else {
        println!(
            "Warm-up: {compiled}/{} compiled, {failed} failed, {remaining} pending in {:.1}s ({})",
            work.jobs.len(),
            start.elapsed().as_secs_f64(),
            work.cache.display()
        );
        if timed_out {
            println!(
                "Time budget reached. Rerun the same command to resume from the last checkpoint."
            );
        }
    }
    if !timed_out && remaining == 0 && failed == 0 {
        WARM_COMPLETE.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if !timed_out && failed > 0 {
        return Err("some pipelines failed to warm. Use --retry-failed to try them again".into());
    }
    Ok(())
}

#[cfg(windows)]
mod windows_job {
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command};

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimits {
        process_time: i64,
        job_time: i64,
        flags: u32,
        minimum_working_set: usize,
        maximum_working_set: usize,
        active_processes: u32,
        affinity: usize,
        priority: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimits {
        basic: BasicLimits,
        io_counters: [u64; 6],
        process_memory: usize,
        job_memory: usize,
        peak_process_memory: usize,
        peak_job_memory: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            class: i32,
            data: *const c_void,
            len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    }

    pub(super) struct Job(OwnedHandle);

    impl Job {
        pub(super) fn new(command: &mut Command) -> io::Result<Self> {
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
            const KILL_ON_JOB_CLOSE: u32 = 0x2000;
            const EXTENDED_LIMIT_INFORMATION: i32 = 9;
            // Combine CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS
            // so 400-job warm batches run cleanly in the background without starving the desktop.
            command.creation_flags(
                CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS,
            );
            let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let job = Self(unsafe { OwnedHandle::from_raw_handle(handle) });
            let mut limits = ExtendedLimits::default();
            limits.basic.flags = KILL_ON_JOB_CLOSE;
            let ok = unsafe {
                SetInformationJobObject(
                    job.0.as_raw_handle(),
                    EXTENDED_LIMIT_INFORMATION,
                    (&raw const limits).cast(),
                    std::mem::size_of_val(&limits) as u32,
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(job)
        }

        pub(super) fn attach(&self, child: &Child) -> io::Result<()> {
            let ok =
                unsafe { AssignProcessToJobObject(self.0.as_raw_handle(), child.as_raw_handle()) };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    #[cfg(test)]
    #[test]
    fn closing_the_job_terminates_its_worker() {
        let mut command = Command::new("powershell.exe");
        command.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Start-Sleep -Seconds 10",
        ]);
        let job = Job::new(&mut command).unwrap();
        let mut child = command.spawn().unwrap();
        if let Err(error) = job.attach(&child) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("failed to attach test worker: {error}");
        }
        assert!(child.try_wait().unwrap().is_none());
        drop(job);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if child.try_wait().unwrap().is_some() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = child.kill();
        let _ = child.wait();
        panic!("worker was still running after the job closed");
    }
}

/// The worker arms the watchdog only while making a driver compilation call.
struct DriverCall {
    started: Instant,
    armed: Arc<AtomicBool>,
}

struct DriverCallGuard(Arc<AtomicBool>);

impl Drop for DriverCallGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn watch_driver_calls(calls: Receiver<DriverCall>, timeout: Duration, expired: impl FnOnce()) {
    let Ok(mut call) = calls.recv() else { return };
    loop {
        let remaining = timeout.saturating_sub(call.started.elapsed());
        match calls.recv_timeout(remaining) {
            Ok(next) => call = next,
            Err(RecvTimeoutError::Disconnected) => return,
            Err(RecvTimeoutError::Timeout) => {
                if call.armed.swap(false, Ordering::AcqRel) {
                    expired();
                    return;
                }
                match calls.recv() {
                    Ok(next) => call = next,
                    Err(_) => return,
                }
            }
        }
    }
}

fn emit_job_progress(job: u64, status: Status) {
    println!(
        "{}",
        serde_json::json!({
            "event": "pipeline", "job": format!("{job:016x}"), "status": status,
        })
    );
}

pub fn worker(request: &Path) -> Result<(), String> {
    let work: Work = read_json(request)?;
    let progress_file = sidecar(&work.cache, "progress.json");
    let active_file = sidecar(&work.cache, "active.json");
    let inflight_file = inflight_marker_path(&work.cache);
    let runner = ComputeRunner::new().map_err(|e| format!("Vulkan runner failed: {e}"))?;
    let mut progress = load_progress(&progress_file)?;
    let adapter = runner.adapter_cache_key();
    if progress.adapter != adapter {
        progress = Progress {
            adapter: adapter.clone(),
            ..Default::default()
        };
    }
    // Recover from a hard crash (BSOD/TDR/power loss) via prebuild-inflight.txt
    if let Some(crashed_id) = consume_inflight_crash_marker(&inflight_file)? {
        if !work.retry_failed {
            progress.jobs.entry(crashed_id).or_insert(Status::Crashed);
        }
    }
    let reused = runner
        .load_pipeline_cache(&work.cache)
        .map_err(|e| e.to_string())?;
    progress.jobs.retain(|_, status| match status {
        Status::Compiled => reused,
        other => !work.retry_failed && is_permanently_excluded(*other),
    });
    save_json(&progress_file, &progress)?;
    let (watch, calls) = mpsc::channel();
    let stall_timeout = work.stall_timeout;
    std::thread::Builder::new()
        .name("strata-warm-watchdog".into())
        .spawn(move || {
            watch_driver_calls(calls, stall_timeout, || {
                std::process::exit(STALLED_EXIT_CODE);
            })
        })
        .map_err(|error| error.to_string())?;
    let mut checkpoint = Instant::now();
    let mut completed = 0;
    let memory = RamCommitGovernor::default();
    for job in work.jobs {
        if progress.jobs.contains_key(&job.id) {
            continue;
        }
        if !memory.has_headroom() {
            if completed > 0 {
                save_checkpoint(&runner, &work.cache, &progress_file, &progress)?;
                completed = 0;
            }
            eprintln!("[WARN] Pipeline warm-up paused for host memory headroom");
            while !memory.has_headroom() {
                std::thread::sleep(Duration::from_millis(500));
            }
        }
        let bytes = read_input(&job.path)?;
        if fingerprint(&job.path, &bytes) != job.id {
            return Err(format!(
                "pipeline input changed during warm-up: {}",
                job.path.display()
            ));
        }
        save_json(
            &active_file,
            &Active {
                adapter: adapter.clone(),
                job: job.id,
            },
        )?;
        write_inflight_marker(&inflight_file, job.id, &job.path)?;
        let built = {
            let guard = DriverCallGuard(Arc::new(AtomicBool::new(true)));
            watch
                .send(DriverCall {
                    started: Instant::now(),
                    armed: guard.0.clone(),
                })
                .map_err(|error| error.to_string())?;
            if job.path.extension().is_some_and(|ext| ext == "json") {
                runner.warm_recipe(&bytes).map_err(|e| e.to_string())?
            } else {
                runner.pipeline_for(&spirv_words(&bytes), None).is_ok()
            }
        };
        remove_if_exists(&active_file)?;
        remove_if_exists(&inflight_file)?;
        if !built {
            eprintln!("[WARN] Pipeline warm-up failed for {}", job.path.display());
        }
        let status = if built {
            Status::Compiled
        } else {
            Status::Failed
        };
        progress.jobs.insert(job.id, status);
        if work.progress_json {
            emit_job_progress(job.id, status);
        }
        completed += 1;
        if completed == CHECKPOINT_JOBS || checkpoint.elapsed() >= CHECKPOINT_INTERVAL {
            save_checkpoint(&runner, &work.cache, &progress_file, &progress)?;
            completed = 0;
            checkpoint = Instant::now();
        }
    }
    if completed > 0 || !reused {
        save_checkpoint(&runner, &work.cache, &progress_file, &progress)?;
    }
    Ok(())
}

/// Removes all runtime cache subdirectories (`shaders`, `pipelines`, `prepared`,
/// `images`, `dxil`, `warm`, `dstorage`) under `cache_root`, returning how many were removed.
#[allow(dead_code)]
pub fn clear_all_runtime_caches(cache_root: &Path) -> std::io::Result<usize> {
    let mut removed = 0usize;
    for sub in [
        "shaders",
        "pipelines",
        "prepared",
        "images",
        "dxil",
        "warm",
        "dstorage",
    ] {
        let dir = cache_root.join(sub);
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// Marker file inside Strata's AppData root recording the last cleaned build fingerprint.
pub const BUILD_STAMP_FILE: &str = ".build-stamp";

/// Outcome of an AppData build-change autoclean pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppDataCleanReport {
    pub cleaned: bool,
    pub previous_build: Option<String>,
    pub current_build: String,
    pub removed_entries: usize,
}

/// Cleans stale build-sensitive runtime artifacts under `appdata_root`
/// (`Cache/*`, `cache/*`, `driver-cache`, `Overlay`, and `Data/*/temp`)
/// whenever `.build-stamp` does not match `current_build` (or `force` is true).
///
/// User saves (`Data/*/saves`, `saves`, `save-profiles`), `Launcher/`, and
/// `presets/` are strictly preserved.
pub fn autoclean_stale_appdata(
    appdata_root: &Path,
    current_build: &str,
    force: bool,
) -> io::Result<AppDataCleanReport> {
    let current = current_build.trim().to_string();
    if !appdata_root.is_dir() {
        return Ok(AppDataCleanReport {
            cleaned: false,
            previous_build: None,
            current_build: current,
            removed_entries: 0,
        });
    }
    let stamp_path = appdata_root.join(BUILD_STAMP_FILE);
    let previous_build = fs::read_to_string(&stamp_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    if !force && previous_build.as_deref() == Some(current.as_str()) {
        return Ok(AppDataCleanReport {
            cleaned: false,
            previous_build,
            current_build: current,
            removed_entries: 0,
        });
    }

    let mut removed_entries = 0usize;
    if force {
        for cache_name in ["Cache", "cache"] {
            let cache_root = appdata_root.join(cache_name);
            if cache_root.is_dir() {
                removed_entries += clear_all_runtime_caches(&cache_root)?;
                for marker in [
                    LAST_BUILD_FILE,
                    COMPILER_VERSION_FILE,
                    ADAPTER_KEY_FILE,
                    SETTINGS_HASH_FILE,
                    INFLIGHT_MARKER_FILE,
                ] {
                    let p = cache_root.join(marker);
                    if p.is_file() {
                        fs::remove_file(&p)?;
                        removed_entries += 1;
                    }
                }
            }
        }
        let driver_cache = appdata_root.join("driver-cache");
        if driver_cache.is_dir() {
            fs::remove_dir_all(&driver_cache)?;
            removed_entries += 1;
        }
    } else {
        for cache_name in ["Cache", "cache"] {
            let inflight = appdata_root.join(cache_name).join(INFLIGHT_MARKER_FILE);
            if inflight.is_file() {
                fs::remove_file(&inflight)?;
                removed_entries += 1;
            }
        }
    }

    let overlay_dir = appdata_root.join("Overlay");
    if overlay_dir.is_dir() {
        fs::remove_dir_all(&overlay_dir)?;
        removed_entries += 1;
    }

    let data_root = appdata_root.join("Data");
    if data_root.is_dir() {
        for entry in fs::read_dir(&data_root)? {
            let entry = entry?;
            let temp_dir = entry.path().join("temp");
            if temp_dir.is_dir() {
                fs::remove_dir_all(&temp_dir)?;
                removed_entries += 1;
            }
        }
    }

    fs::write(&stamp_path, format!("{current}\n"))?;
    Ok(AppDataCleanReport {
        cleaned: true,
        previous_build,
        current_build: current,
        removed_entries,
    })
}

#[cfg(test)]
mod autoclean_tests {
    use super::*;

    #[test]
    fn autoclean_removes_stale_caches_and_preserves_saves_and_launcher() {
        let root = std::env::temp_dir().join(format!(
            "strata-autoclean-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("Cache/shaders")).unwrap();
        fs::create_dir_all(root.join("cache/pipelines")).unwrap();
        fs::create_dir_all(root.join("driver-cache")).unwrap();
        fs::create_dir_all(root.join("Overlay/title-01")).unwrap();
        fs::create_dir_all(root.join("Data/title-01/temp")).unwrap();
        fs::create_dir_all(root.join("Data/title-01/saves")).unwrap();
        fs::create_dir_all(root.join("saves")).unwrap();
        fs::create_dir_all(root.join("Launcher")).unwrap();
        fs::create_dir_all(root.join("presets")).unwrap();

        fs::write(root.join("Cache/shaders/a.spv"), b"old").unwrap();
        fs::write(root.join("Overlay/title-01/file.strata-whiteout"), b"").unwrap();
        fs::write(root.join("Data/title-01/temp/scratch.tmp"), b"tmp").unwrap();
        fs::write(root.join("Data/title-01/saves/slot0.sav"), b"save1").unwrap();
        fs::write(root.join("saves/profile.sav"), b"save2").unwrap();
        fs::write(root.join("Launcher/titles.json"), b"{}").unwrap();
        fs::write(root.join("presets/custom.toml"), b"x=1").unwrap();

        let r1 = autoclean_stale_appdata(&root, "0.1.0-debug-abc123", false).unwrap();
        assert!(r1.cleaned);
        assert!(r1.removed_entries >= 2);
        // Normal build-fingerprint changes preserve shader/pipeline/driver caches
        // so rebuilds don't trigger a cold-compile black screen.
        assert!(root.join("Cache/shaders").exists());
        assert!(root.join("cache/pipelines").exists());
        assert!(root.join("driver-cache").exists());
        assert!(!root.join("Overlay").exists());
        assert!(!root.join("Data/title-01/temp").exists());

        // User saves and config must remain untouched.
        assert_eq!(
            fs::read(root.join("Data/title-01/saves/slot0.sav")).unwrap(),
            b"save1"
        );
        assert_eq!(fs::read(root.join("saves/profile.sav")).unwrap(), b"save2");
        assert_eq!(fs::read(root.join("Launcher/titles.json")).unwrap(), b"{}");
        assert_eq!(fs::read(root.join("presets/custom.toml")).unwrap(), b"x=1");

        // Second run with same fingerprint is a no-op.
        let r2 = autoclean_stale_appdata(&root, "0.1.0-debug-abc123", false).unwrap();
        assert!(!r2.cleaned);
        assert_eq!(r2.removed_entries, 0);

        // Explicit force=true wipes runtime and driver caches while preserving saves.
        let r3 = autoclean_stale_appdata(&root, "0.1.0-debug-abc123", true).unwrap();
        assert!(r3.cleaned);
        assert!(!root.join("Cache/shaders").exists());
        assert!(!root.join("cache/pipelines").exists());
        assert!(!root.join("driver-cache").exists());
        assert_eq!(
            fs::read(root.join("Data/title-01/saves/slot0.sav")).unwrap(),
            b"save1"
        );

        let _ = fs::remove_dir_all(&root);
    }
}

/// Returns the path to `prebuild-inflight.txt` next to the pipeline cache.
pub fn inflight_marker_path(cache: &Path) -> PathBuf {
    cache
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join(INFLIGHT_MARKER_FILE)
}

fn write_inflight_marker(path: &Path, job_id: u64, job_path: &Path) -> Result<(), String> {
    let content = format!("{job_id:016x}\t{}\n", job_path.display());
    write_atomic(path, content.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
}

/// If `prebuild-inflight.txt` exists from a prior hard crash, returns the
/// job ID to skip and removes the marker.
pub fn consume_inflight_crash_marker(path: &Path) -> Result<Option<u64>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let content = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    remove_if_exists(path)?;
    let id = content
        .split_whitespace()
        .next()
        .and_then(|hex| u64::from_str_radix(hex, 16).ok());
    Ok(id)
}

/// Checks `translator-version.txt` in `cache_dir`. When `strata_shader::cache::COMPILER_VERSION`
/// changes, purges incompatible driver pipeline cache (`cache`) and old `.spv` files while
/// preserving the title pipeline book (`warm_order.json` and recipe `.json` files).
pub fn purge_cache_on_version_mismatch(cache_dir: &Path, cache: &Path) -> Result<bool, String> {
    let version_file = cache_dir.join(COMPILER_VERSION_FILE);
    let current = strata_shader::cache::COMPILER_VERSION.to_string();
    let previous = fs::read_to_string(&version_file)
        .ok()
        .map(|s| s.trim().to_string());
    let mismatched = previous.as_deref().is_some_and(|prev| prev != current);
    if mismatched {
        remove_if_exists(cache)?;
        remove_if_exists(&sidecar(cache, "progress.json"))?;
        remove_if_exists(&inflight_marker_path(cache))?;
        let current_prefix = format!("v{}_", strata_shader::cache::COMPILER_VERSION);
        if let Ok(entries) = fs::read_dir(cache_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|ext| ext == "spv")
                    && !p
                        .file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with(&current_prefix))
                {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }
    if previous.as_deref() != Some(current.as_str()) {
        write_atomic(&version_file, format!("{current}\n").as_bytes())
            .map_err(|e| format!("{}: {e}", version_file.display()))?;
    }
    Ok(mismatched)
}

fn save_checkpoint(
    runner: &ComputeRunner,
    cache: &Path,
    path: &Path,
    progress: &Progress,
) -> Result<(), String> {
    runner
        .save_pipeline_cache(cache)
        .map_err(|e| e.to_string())?;
    save_json(path, progress)
}

fn spirv_words(bytes: &[u8]) -> Vec<u32> {
    if !bytes.len().is_multiple_of(4) {
        return Vec::new();
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn is_compute_spirv(words: &[u32]) -> bool {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return false;
    }
    let mut rest = &words[5..];
    while let Some(&header) = rest.first() {
        let length = (header >> 16) as usize;
        if length == 0 || length > rest.len() {
            break;
        }
        if header & 0xffff == 15
            && length >= 4
            && rest[1..2] == [5]
            && rest[3] == u32::from_le_bytes(*b"main")
            && length >= 5
            && rest[4] & 0xff == 0
        {
            return true;
        }
        rest = &rest[length..];
    }
    false
}

fn fingerprint(path: &Path, bytes: &[u8]) -> u64 {
    let mut hash = DefaultHasher::new();
    path.extension().hash(&mut hash);
    bytes.hash(&mut hash);
    hash.finish()
}

fn read_input(path: &Path) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err(format!("pipeline input exceeds 64 MiB: {}", path.display()));
    }
    Ok(bytes)
}

fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".warm.{suffix}"));
    PathBuf::from(name)
}

fn remove_if_exists(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    serde_json::from_slice(&read_input(path)?).map_err(|e| format!("{}: {e}", path.display()))
}

fn load_progress(path: &Path) -> Result<Progress, String> {
    if path.try_exists().map_err(|e| e.to_string())? {
        read_json(path)
    } else {
        Ok(Progress::default())
    }
}

fn save_json(path: &Path, data: &impl Serialize) -> Result<(), String> {
    let json = serde_json::to_vec(data).map_err(|e| e.to_string())?;
    write_atomic(path, &json).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn last_build_marker_makes_cache_warm() {
        let dir = std::env::temp_dir().join(format!("strata-lastbuild-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        assert!(!check_cache_freshness(&dir, "9.9.9").is_warm());
        write_last_build(&dir, "9.9.9").unwrap();
        assert!(check_cache_freshness(&dir, "9.9.9").is_warm());
        assert!(!check_cache_freshness(&dir, "9.9.8").is_warm());
        let _ = fs::remove_dir_all(&dir);
    }

    use super::*;

    #[test]
    fn watchdog_expires_only_an_armed_driver_call() {
        let (watch, calls) = mpsc::channel();
        let (expired, notification) = mpsc::channel();
        let watchdog = std::thread::spawn(move || {
            watch_driver_calls(calls, Duration::from_millis(10), || {
                expired.send(()).unwrap()
            });
        });
        let send_call = || {
            let guard = DriverCallGuard(Arc::new(AtomicBool::new(true)));
            watch
                .send(DriverCall {
                    started: Instant::now(),
                    armed: guard.0.clone(),
                })
                .unwrap();
            guard
        };
        // Send a call that finished before its deadline. Build it disarmed
        // so the test remains deterministic under scheduler delays.
        watch
            .send(DriverCall {
                started: Instant::now(),
                armed: Arc::new(AtomicBool::new(false)),
            })
            .unwrap();
        assert_eq!(
            notification.recv_timeout(Duration::from_millis(30)),
            Err(RecvTimeoutError::Timeout)
        );
        let _pending = send_call();
        notification.recv_timeout(Duration::from_secs(2)).unwrap();
        watchdog.join().unwrap();
    }

    #[test]
    fn manifest_order_takes_priority_over_filename_order() {
        let dir = std::env::temp_dir().join(format!("strata-warm-order-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let manifest = dir.join("manifest.json");
        fs::write(&manifest, r#"["z.spv","a.spv","z.spv"]"#).unwrap();
        fs::write(dir.join("z.spv"), strata_runtime_shaders::UPSCALE_EASU_SPV).unwrap();
        fs::write(dir.join("a.spv"), strata_runtime_shaders::UPSCALE_RCAS_SPV).unwrap();
        let jobs = find_jobs(&dir, Some(&manifest), false, 0);
        fs::remove_file(manifest).unwrap();
        fs::remove_file(dir.join("a.spv")).unwrap();
        fs::remove_file(dir.join("z.spv")).unwrap();
        fs::remove_dir(&dir).unwrap();
        let paths: Vec<_> = jobs.unwrap().into_iter().map(|job| job.path).collect();
        assert_eq!(paths, [dir.join("z.spv"), dir.join("a.spv")]);
    }

    #[test]
    fn adaptive_concurrency_and_shared_quarantine_work() {
        let mut ac = AdaptiveConcurrency::new(8);
        assert_eq!(ac.lanes(), 8);
        assert_eq!(ac.on_device_lost(), 4);
        assert_eq!(ac.on_device_lost(), 2);
        assert_eq!(ac.on_device_lost(), 1);
        assert_eq!(ac.on_device_lost(), 1);

        let dir = std::env::temp_dir().join(format!("strata-warm-q-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let qpath = dir.join("quarantine.json");
        let mut q = SharedQuarantine::load(&qpath);
        q.quarantine(0xDEAD_BEEF);
        q.save(&qpath).unwrap();
        let q2 = SharedQuarantine::load(&qpath);
        assert!(q2.is_quarantined(0xDEAD_BEEF));
        let _ = fs::remove_dir_all(&dir);
    }
}

/// Returns `true` when the host is on AC power (for `warm --rest` idle fill).
pub fn is_on_ac_power() -> bool {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct SystemPowerStatus {
            ac_line_status: u8,
            battery_flag: u8,
            battery_life_percent: u8,
            system_status_flag: u8,
            battery_life_time: u32,
            battery_full_life_time: u32,
        }
        unsafe extern "system" {
            fn GetSystemPowerStatus(status: *mut SystemPowerStatus) -> i32;
        }
        let mut status = SystemPowerStatus::default();
        if unsafe { GetSystemPowerStatus(&mut status) } != 0 {
            return status.ac_line_status != 0;
        }
        true
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// Cross-process RAM/commit governor enforcing a 1 GiB free-commit floor.
#[derive(Debug, Clone, Copy)]
pub struct RamCommitGovernor {
    pub floor_bytes: u64,
}

impl Default for RamCommitGovernor {
    fn default() -> Self {
        Self {
            floor_bytes: 1024 * 1024 * 1024,
        }
    }
}

impl RamCommitGovernor {
    pub fn has_headroom(&self) -> bool {
        #[cfg(windows)]
        {
            #[repr(C)]
            #[derive(Default)]
            struct MemoryStatusEx {
                dw_length: u32,
                dw_memory_load: u32,
                ull_total_phys: u64,
                ull_avail_phys: u64,
                ull_total_page_file: u64,
                ull_avail_page_file: u64,
                ull_total_virtual: u64,
                ull_avail_virtual: u64,
                ull_avail_extended_virtual: u64,
            }
            unsafe extern "system" {
                fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
            }
            let mut st = MemoryStatusEx {
                dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
                ..Default::default()
            };
            if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 {
                return st.ull_avail_page_file >= self.floor_bytes
                    && st.ull_avail_phys >= self.floor_bytes / 2;
            }
            true
        }
        #[cfg(target_os = "linux")]
        {
            let available_kib = std::fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|text| {
                    text.lines().find_map(|line| {
                        line.strip_prefix("MemAvailable:")?
                            .split_whitespace()
                            .next()?
                            .parse::<u64>()
                            .ok()
                    })
                });
            available_kib.is_none_or(|kib| kib >= self.floor_bytes.div_ceil(1024))
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            true
        }
    }
}

/// Named cross-process mutex guarding cold-cache AMD mesh `vkCreateGraphicsPipelines`.
#[allow(dead_code)]
pub struct AmdMeshPipelineMutex {
    #[cfg(windows)]
    handle: *mut std::ffi::c_void,
}

#[allow(dead_code)]
impl AmdMeshPipelineMutex {
    pub fn acquire() -> Option<Self> {
        #[cfg(windows)]
        {
            unsafe extern "system" {
                fn CreateMutexW(
                    attrs: *mut std::ffi::c_void,
                    initial_owner: i32,
                    name: *const u16,
                ) -> *mut std::ffi::c_void;
                fn WaitForSingleObject(handle: *mut std::ffi::c_void, ms: u32) -> u32;
            }
            let name: Vec<u16> = "Local\\StrataAmdColdMeshPipelineMutex\0"
                .encode_utf16()
                .collect();
            let handle = unsafe { CreateMutexW(std::ptr::null_mut(), 0, name.as_ptr()) };
            if handle.is_null() {
                return None;
            }
            let _ = unsafe { WaitForSingleObject(handle, 30_000) };
            Some(Self { handle })
        }
        #[cfg(not(windows))]
        {
            Some(Self {})
        }
    }
}

#[allow(dead_code)]
impl Drop for AmdMeshPipelineMutex {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            unsafe extern "system" {
                fn ReleaseMutex(handle: *mut std::ffi::c_void) -> i32;
                fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
            }
            unsafe {
                ReleaseMutex(self.handle);
                CloseHandle(self.handle);
            }
        }
    }
}

/// Adaptive warm-up lane concurrency controller that halves lanes on device loss.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct AdaptiveConcurrency {
    lanes: usize,
}

#[allow(dead_code)]
impl AdaptiveConcurrency {
    pub fn new(initial: usize) -> Self {
        Self {
            lanes: initial.max(1),
        }
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    pub fn on_device_lost(&mut self) -> usize {
        self.lanes = (self.lanes / 2).max(1);
        self.lanes
    }
}

/// Shared runtime/warm-up quarantine list for known-bad pipeline hashes.
#[derive(Debug, Default, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct SharedQuarantine {
    pub bad_jobs: BTreeSet<u64>,
}

#[allow(dead_code)]
impl SharedQuarantine {
    pub fn load(path: &Path) -> Self {
        fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn quarantine(&mut self, id: u64) {
        self.bad_jobs.insert(id);
    }

    pub fn is_quarantined(&self, id: u64) -> bool {
        self.bad_jobs.contains(&id)
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let bytes = serde_json::to_vec_pretty(self).map_err(io::Error::other)?;
        write_atomic(path, &bytes)
    }
}

#[cfg(test)]
mod p1_tests {
    use super::*;

    #[test]
    fn inflight_marker_records_and_consumes_crashed_job() {
        let dir = std::env::temp_dir().join(format!("strata_p1_inflight_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = dir.join("pipelines.bin");
        let marker = inflight_marker_path(&cache);

        assert_eq!(consume_inflight_crash_marker(&marker).unwrap(), None);
        write_inflight_marker(&marker, 0xdead_beef_cafe_1234, Path::new("shader.spv")).unwrap();
        assert!(marker.exists());
        assert_eq!(
            consume_inflight_crash_marker(&marker).unwrap(),
            Some(0xdead_beef_cafe_1234)
        );
        assert!(!marker.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn version_mismatch_purges_old_cache_but_preserves_pipeline_book() {
        let dir = std::env::temp_dir().join(format!("strata_p1_ver_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = dir.join("pipelines.bin");
        let recipe = dir.join("recipe_01.json");
        let old_spv = dir.join("v0_old.spv");
        let ver_file = dir.join(COMPILER_VERSION_FILE);

        fs::write(&cache, b"old-cache").unwrap();
        fs::write(&recipe, b"{}").unwrap();
        fs::write(&old_spv, b"spv").unwrap();
        fs::write(&ver_file, b"0\n").unwrap();

        let purged = purge_cache_on_version_mismatch(&dir, &cache).unwrap();
        assert!(purged);
        assert!(!cache.exists());
        assert!(!old_spv.exists());
        assert!(recipe.exists(), "pipeline book recipes must be preserved");
        assert!(!purge_cache_on_version_mismatch(&dir, &cache).unwrap());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn warm_if_needed_skips_when_fresh_and_runs_when_stale() {
        let dir = std::env::temp_dir().join(format!("strata_p1_if_needed_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = dir.join("pipelines.bin");

        assert!(!is_warm_up_to_date(&dir, &cache, "0.1.0"));

        write_last_build(&dir, "0.1.0").unwrap();
        assert!(
            !is_warm_up_to_date(&dir, &cache, "0.1.0"),
            "missing cache file must not skip"
        );

        fs::write(&cache, b"vk-cache").unwrap();
        assert!(
            !is_warm_up_to_date(&dir, &cache, "0.1.0"),
            "missing translator-version.txt must not skip"
        );

        fs::write(
            dir.join(COMPILER_VERSION_FILE),
            format!("{}\n", strata_shader::cache::COMPILER_VERSION),
        )
        .unwrap();
        assert!(is_warm_up_to_date(&dir, &cache, "0.1.0"));
        assert!(
            !is_warm_up_to_date(&dir, &cache, "0.2.0"),
            "mismatched build version must not skip"
        );

        let settings = current_warm_settings_hash();
        assert!(
            !is_warm_up_to_date_for(&dir, &cache, "0.1.0", Some("gpu-a"), Some(&settings)),
            "missing adapter-key.txt must not skip when adapter is checked"
        );
        write_warm_stamp(&dir, "0.1.0", Some("gpu-a"), &settings).unwrap();
        assert!(is_warm_up_to_date_for(
            &dir,
            &cache,
            "0.1.0",
            Some("gpu-a"),
            Some(&settings)
        ));
        assert!(
            !is_warm_up_to_date_for(&dir, &cache, "0.1.0", Some("gpu-b"), Some(&settings)),
            "changed GPU/driver adapter must invalidate warm state"
        );
        assert!(
            !is_warm_up_to_date_for(
                &dir,
                &cache,
                "0.1.0",
                Some("gpu-a"),
                Some("0000000000000000")
            ),
            "changed effective settings hash must invalidate warm state"
        );
        fs::write(dir.join(SETTINGS_HASH_FILE), "deadbeefdeadbeef\n").unwrap();
        assert!(
            !is_warm_up_to_date(&dir, &cache, "0.1.0"),
            "stale warm-settings-hash.txt must invalidate is_warm_up_to_date"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_all_runtime_caches_removes_dstorage_and_peers() {
        let dir = std::env::temp_dir().join(format!("strata_clear_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for sub in [
            "shaders",
            "pipelines",
            "prepared",
            "images",
            "dxil",
            "warm",
            "dstorage",
        ] {
            let sub_dir = dir.join(sub);
            fs::create_dir_all(&sub_dir).unwrap();
            fs::write(sub_dir.join("dummy.bin"), b"x").unwrap();
        }
        let removed = clear_all_runtime_caches(&dir).unwrap();
        assert_eq!(removed, 7);
        assert!(!dir.join("dstorage").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
