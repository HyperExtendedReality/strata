mod library;
mod missions;
pub mod preload;
pub mod profiles;
mod ps5save;
mod readiness;
mod runner;
pub mod save_history;
mod services;
pub mod updates;

use library::{
    load_builds, load_settings, now_unix_secs, save_builds, save_settings, scan_game_folder,
    GameBuild, LauncherSettings,
};
use runner::{discover_strata_cli, PrecompileProgress, RunnerState, RunnerStatus};
use std::path::Path;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, State};

struct AppState {
    runner: Arc<Mutex<RunnerState>>,
    loading_stream: Arc<Mutex<services::LoadingStreamStatus>>,
}

#[tauri::command]
fn get_builds() -> Result<Vec<GameBuild>, String> {
    load_builds()
}

#[tauri::command]
fn load_game_build(folder_path: String) -> Result<GameBuild, String> {
    let folder = Path::new(&folder_path);
    let scanned = scan_game_folder(folder)?;
    let mut builds = load_builds()?;

    if let Some(existing) = builds
        .iter()
        .find(|b| b.folder_path.eq_ignore_ascii_case(&folder_path))
    {
        return Ok(existing.clone());
    }

    let build = GameBuild {
        id: format!("build_{}", now_unix_secs()),
        title: scanned.title,
        folder_path,
        exe_path: scanned.exe_path,
        candidate_exes: scanned.candidate_exes,
        added_at: now_unix_secs(),
        last_played_at: None,
    };

    builds.insert(0, build.clone());
    save_builds(&builds)?;
    Ok(build)
}

#[tauri::command]
fn select_build_exe(id: String, exe_path: String) -> Result<GameBuild, String> {
    let mut builds = load_builds()?;
    let Some(slot) = builds.iter_mut().find(|b| b.id == id) else {
        return Err("Build not found.".to_string());
    };
    slot.exe_path = exe_path;
    let out = slot.clone();
    save_builds(&builds)?;
    Ok(out)
}

#[tauri::command]
fn delete_build(id: String) -> Result<(), String> {
    let mut builds = load_builds()?;
    builds.retain(|b| b.id != id);
    save_builds(&builds)
}

#[tauri::command]
fn get_settings() -> Result<LauncherSettings, String> {
    load_settings()
}

#[tauri::command]
fn save_launcher_settings(settings: LauncherSettings) -> Result<LauncherSettings, String> {
    save_settings(&settings)?;
    Ok(settings)
}

#[tauri::command]
async fn launch_build(
    app: AppHandle,
    state: State<'_, AppState>,
    id: String,
) -> Result<String, String> {
    let mut builds = load_builds()?;
    let Some(slot) = builds.iter_mut().find(|b| b.id == id) else {
        return Err("Build not found.".to_string());
    };
    slot.last_played_at = Some(now_unix_secs());
    let build = slot.clone();
    save_builds(&builds)?;
    let settings = load_settings()?;
    runner::start_build(app, state.runner.clone(), &build, &settings).await
}

#[tauri::command]
async fn stop_build(state: State<'_, AppState>) -> Result<(), String> {
    runner::stop_build(state.runner.clone()).await
}

#[tauri::command]
async fn skip_precompile(app: AppHandle, state: State<'_, AppState>) -> Result<bool, String> {
    runner::skip_precompile(app, state.runner.clone()).await
}

#[tauri::command]
fn get_precompile_progress(
    state: State<'_, AppState>,
) -> Result<Option<PrecompileProgress>, String> {
    let guard = state.runner.lock().map_err(|_| "Runner lock poisoned")?;
    Ok(guard.precompile_progress.clone())
}

#[tauri::command]
async fn probe_gpu(app: AppHandle) -> Result<(), String> {
    let settings = load_settings()?;
    runner::run_gpu_probe(app, &settings).await
}

#[tauri::command]
fn get_runner_status(state: State<'_, AppState>) -> Result<RunnerStatus, String> {
    let settings = load_settings().unwrap_or_default();
    let guard = state.runner.lock().map_err(|_| "Runner lock poisoned")?;
    Ok(RunnerStatus {
        running: guard.child.is_some(),
        active_build_id: guard.active_build_id.clone(),
        runner_path: discover_strata_cli(&settings.runner_override)
            .map(|p| p.to_string_lossy().to_string()),
    })
}

#[tauri::command]
fn get_missions(vram_gib: u32) -> Vec<missions::MissionSpec> {
    missions::builtin_missions(vram_gib)
}

#[tauri::command]
fn fix_shaders_cache(cache_dir: String) -> Result<usize, String> {
    missions::fix_shaders_reset_cache(Path::new(&cache_dir))
}

#[tauri::command]
fn import_ps5_save_dir(
    source_dir: String,
    dest_dir: String,
) -> Result<ps5save::SaveTransferReport, String> {
    ps5save::import_ps5_save(Path::new(&source_dir), Path::new(&dest_dir))
}

#[tauri::command]
fn transfer_save_dir(
    source_dir: String,
    dest_dir: String,
    source_format: String,
) -> Result<ps5save::SaveTransferReport, String> {
    ps5save::transfer_save_folder(Path::new(&source_dir), Path::new(&dest_dir), &source_format)
}

#[tauri::command]
fn get_default_upscaler_panel() -> preload::LiveUpscalerPanel {
    preload::LiveUpscalerPanel::default()
}

#[tauri::command]
fn get_readiness_checks(agility_sdk_dir: Option<String>) -> Vec<readiness::ReadinessCheck> {
    readiness::run_readiness_checks(agility_sdk_dir.as_deref().map(Path::new))
}

#[tauri::command]
fn get_recommended_preset(vram_gib: u32, adapter_name: String) -> readiness::RecommendedPreset {
    readiness::recommend_preset(vram_gib, &adapter_name)
}

#[tauri::command]
fn create_crash_report(
    build_title: String,
    adapter_name: String,
    vram_gib: u32,
    error_summary: String,
) -> readiness::CrashReportDraft {
    readiness::build_crash_report(&build_title, &adapter_name, vram_gib, &error_summary)
}

#[tauri::command]
fn get_idle_warm_status(
    state: State<'_, AppState>,
    on_ac_power: Option<bool>,
) -> Result<services::IdleWarmStatus, String> {
    let settings = load_settings().unwrap_or_default();
    let ac = on_ac_power.unwrap_or_else(services::query_host_ac_power);
    let running = state
        .runner
        .lock()
        .map_err(|_| "Runner lock poisoned")?
        .child
        .is_some();
    Ok(services::evaluate_idle_warm(
        settings.idle_ac_warm,
        ac,
        running,
    ))
}

#[tauri::command]
fn get_sdk_components(sdk_root: String) -> Vec<services::SdkComponentEntry> {
    services::list_sdk_components(Path::new(&sdk_root))
}

#[tauri::command]
fn rollback_sdk_component(
    sdk_root: String,
    component_id: String,
    target_version: String,
) -> Result<String, String> {
    services::rollback_sdk_component(Path::new(&sdk_root), &component_id, &target_version)
}

#[tauri::command]
fn get_isolated_amd_driver_cache(cache_root: String) -> String {
    services::isolated_amd_driver_cache_dir(Path::new(&cache_root))
        .to_string_lossy()
        .into_owned()
}

#[tauri::command]
fn get_discord_presence(active_title: Option<String>) -> services::DiscordPresencePayload {
    let settings = load_settings().unwrap_or_default();
    services::build_discord_presence(settings.discord_rpc, active_title.as_deref())
}

#[tauri::command]
fn check_launcher_updates() -> services::UpdateCheckResult {
    services::check_for_updates(env!("CARGO_PKG_VERSION"))
}

#[tauri::command]
fn get_loading_stream_status(state: State<'_, AppState>) -> services::LoadingStreamStatus {
    let settings = load_settings().unwrap_or_default();
    let mut status = state
        .loading_stream
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    status.audio_auto_muted = settings.auto_mute_loading;
    if let Ok(runner) = state.runner.lock() {
        if let Some(ref prog) = runner.precompile_progress {
            status.pipelines_hydrated = prog.done.min(u32::MAX as u64) as u32;
            status.pipelines_total = prog.total.min(u32::MAX as u64) as u32;
            if status.active_archive == "none" && prog.total > 0 {
                status.active_archive = "pipeline-cache".to_string();
            }
        }
    }
    status
}

#[tauri::command]
fn list_player_profiles() -> Result<profiles::ProfileStore, String> {
    let root = std::env::var_os("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("Strata");
    profiles::ProfileStore::load_or_init(&root)
}

#[tauri::command]
fn create_player_profile(name: String) -> Result<profiles::PlayerProfile, String> {
    let root = std::env::var_os("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("Strata");
    let mut store = profiles::ProfileStore::load_or_init(&root)?;
    store.add_profile(&root, &name)
}

#[tauri::command]
fn switch_player_profile(slot: u8) -> Result<profiles::PlayerProfile, String> {
    let root = std::env::var_os("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("Strata");
    let mut store = profiles::ProfileStore::load_or_init(&root)?;
    store.switch_active(&root, slot)
}

#[tauri::command]
fn create_save_snapshot(
    label: String,
    kind: String,
) -> Result<save_history::SaveSnapshotMeta, String> {
    let root = std::env::var_os("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("Strata");
    save_history::create_snapshot(
        &root.join("saves"),
        &root.join("save-history"),
        &label,
        &kind,
    )
}

#[tauri::command]
fn import_save_snapshot(zip_path: String) -> Result<save_history::SaveSnapshotMeta, String> {
    let root = std::env::var_os("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("Strata");
    save_history::import_snapshot_with_recovery(
        Path::new(&zip_path),
        &root.join("saves"),
        &root.join("save-history"),
    )
}

#[tauri::command]
fn check_github_updates(offline: bool, force_manual: bool) -> updates::UpdateCheckResult {
    let root = std::env::var_os("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("Strata");
    updates::check_rate_limited_cached(
        &root.join("update-check.json"),
        env!("CARGO_PKG_VERSION"),
        offline,
        force_manual,
    )
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(AppState {
            runner: Arc::new(Mutex::new(RunnerState::default())),
            loading_stream: Arc::new(Mutex::new(services::LoadingStreamStatus::default())),
        })
        .invoke_handler(tauri::generate_handler![
            get_builds,
            load_game_build,
            select_build_exe,
            delete_build,
            get_settings,
            save_launcher_settings,
            launch_build,
            stop_build,
            skip_precompile,
            get_precompile_progress,
            probe_gpu,
            get_runner_status,
            get_missions,
            fix_shaders_cache,
            import_ps5_save_dir,
            transfer_save_dir,
            get_default_upscaler_panel,
            get_readiness_checks,
            get_recommended_preset,
            create_crash_report,
            get_idle_warm_status,
            get_sdk_components,
            rollback_sdk_component,
            get_isolated_amd_driver_cache,
            get_discord_presence,
            check_launcher_updates,
            get_loading_stream_status,
            list_player_profiles,
            create_player_profile,
            switch_player_profile,
            create_save_snapshot,
            import_save_snapshot,
            check_github_updates,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Strata Launcher");
}
