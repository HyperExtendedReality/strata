use crate::library::{launcher_data_root, GameBuild, LauncherSettings};
use serde::Serialize;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PrecompileProgress {
    pub done: u64,
    pub total: u64,
    pub failed: u64,
    pub active: bool,
    pub skipped: bool,
}

pub fn parse_precompile_line(line: &str) -> Option<PrecompileProgress> {
    let mut parts = line.split_whitespace();
    let tag = parts.next()?;
    if !tag.eq_ignore_ascii_case("precompile") {
        return None;
    }
    let done = parts.next()?.parse::<u64>().ok()?;
    let total = parts.next()?.parse::<u64>().ok()?;
    let failed = parts.next()?.parse::<u64>().ok()?;
    Some(PrecompileProgress {
        done,
        total,
        failed,
        active: total > 0 && done < total,
        skipped: false,
    })
}

#[derive(Default)]
pub struct RunnerState {
    pub active_build_id: Option<String>,
    pub child: Option<Child>,
    pub child_stdin: Option<ChildStdin>,
    pub precompile_progress: Option<PrecompileProgress>,
    pub precompile_skipped: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RunnerStatus {
    pub running: bool,
    pub active_build_id: Option<String>,
    pub runner_path: Option<String>,
}

pub fn discover_strata_cli(override_path: &str) -> Option<PathBuf> {
    let trimmed = override_path.trim();
    if !trimmed.is_empty() {
        let p = PathBuf::from(trimmed);
        if p.is_file() {
            return Some(p);
        }
    }
    let exe_name = if cfg!(windows) {
        "strata-cli.exe"
    } else {
        "strata-cli"
    };
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        for rel in [
            format!("../target/diag/{exe_name}"),
            format!("../target/release/{exe_name}"),
            format!("../target/debug/{exe_name}"),
            format!("../../target/diag/{exe_name}"),
            format!("../../target/release/{exe_name}"),
            format!("../../target/debug/{exe_name}"),
            format!("target/diag/{exe_name}"),
            format!("target/release/{exe_name}"),
            format!("target/debug/{exe_name}"),
        ] {
            candidates.push(cwd.join(rel));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub async fn start_build(
    app: AppHandle,
    state: Arc<Mutex<RunnerState>>,
    build: &GameBuild,
    settings: &LauncherSettings,
) -> Result<String, String> {
    if build.exe_path.trim().is_empty() {
        return Err("No executable (.exe) found in this build folder.".to_string());
    }
    let Some(runner) = discover_strata_cli(&settings.runner_override) else {
        return Err("strata-cli.exe not found. Build it with `cargo build -p strata-cli` or set a custom path in Settings.".to_string());
    };

    {
        let guard = state.lock().map_err(|_| "Runner lock poisoned")?;
        if guard.child.is_some() {
            return Err("A game build is already running. Stop it first.".to_string());
        }
    }

    let data_root = launcher_data_root().join("titles");
    let cache_root = launcher_data_root().join("cache");
    let _ = std::fs::create_dir_all(&data_root);
    let _ = std::fs::create_dir_all(&cache_root);

    let mut cmd = Command::new(&runner);
    cmd.arg("run")
        .arg(&build.exe_path)
        .arg("--window")
        .arg("--console")
        .arg(&settings.console_profile)
        .arg("--data-root")
        .arg(&data_root)
        .arg("--unimplemented")
        .arg(&settings.unimplemented_policy)
        .env("STRATA_CACHE_DIR", &cache_root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if !settings.output_resolution.trim().is_empty() {
        cmd.arg("--output").arg(settings.output_resolution.trim());
    }
    if settings.vram_budget != "Automatic" {
        cmd.arg("--vram-budget-gib").arg(&settings.vram_budget);
    }
    if settings.uncapped_present {
        cmd.arg("--uncapped-present");
    }
    if settings.offline {
        cmd.arg("--offline");
    }
    if settings.no_prewarm {
        cmd.arg("--no-prewarm");
    }

    if !settings.gpu_adapter.trim().is_empty() {
        cmd.env("STRATA_GPU_ADAPTER", settings.gpu_adapter.trim());
    }
    if settings.fsr_4k != "off" {
        cmd.env("STRATA_FSR_4K", &settings.fsr_4k);
    }
    if settings.vsync == "on" {
        cmd.env("STRATA_VSYNC", "1");
    } else if settings.vsync == "off" {
        cmd.env("STRATA_VSYNC", "0");
    }
    if settings.mods_enabled {
        cmd.env("STRATA_MODS", "1");
    }
    if settings.hud_overlay {
        cmd.env("STRATA_HUD", "1");
    }
    if settings.ambient_clamp {
        cmd.env("STRATA_AMBIENT_CLAMP", "1");
    }
    if settings.ray_query {
        cmd.env("STRATA_RAY_QUERY", "1");
    }
    if settings.stack_dumps {
        cmd.env("STRATA_STACKS", "1");
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed spawning {}: {e}", runner.display()))?;

    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let build_id = build.id.clone();

    {
        let mut guard = state.lock().map_err(|_| "Runner lock poisoned")?;
        guard.active_build_id = Some(build_id);
        guard.child = Some(child);
        guard.child_stdin = stdin;
        guard.precompile_progress = None;
        guard.precompile_skipped = false;
    }

    if let Some(out) = stdout {
        let app_clone = app.clone();
        let state_clone = state.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(out).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Some(progress) = parse_precompile_line(&line) {
                    let should_emit = {
                        if let Ok(mut guard) = state_clone.lock() {
                            if guard.precompile_skipped {
                                false
                            } else {
                                guard.precompile_progress = Some(progress.clone());
                                true
                            }
                        } else {
                            true
                        }
                    };
                    if should_emit {
                        let _ = app_clone.emit("precompile-progress", progress);
                    }
                }
                let _ = app_clone.emit("runner-log", line);
            }
        });
    }
    if let Some(err) = stderr {
        let app_clone = app.clone();
        let state_clone = state.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(err).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Some(progress) = parse_precompile_line(&line) {
                    let should_emit = {
                        if let Ok(mut guard) = state_clone.lock() {
                            if guard.precompile_skipped {
                                false
                            } else {
                                guard.precompile_progress = Some(progress.clone());
                                true
                            }
                        } else {
                            true
                        }
                    };
                    if should_emit {
                        let _ = app_clone.emit("precompile-progress", progress);
                    }
                }
                let _ = app_clone.emit("runner-log", format!("[stderr] {line}"));
            }
        });
    }

    let state_watch = state.clone();
    let app_watch = app.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            let exited = {
                let mut guard = match state_watch.lock() {
                    Ok(g) => g,
                    Err(_) => break,
                };
                if let Some(ref mut ch) = guard.child {
                    match ch.try_wait() {
                        Ok(Some(status)) => {
                            guard.child = None;
                            guard.child_stdin = None;
                            guard.active_build_id = None;
                            guard.precompile_progress = None;
                            guard.precompile_skipped = false;
                            Some(status.code().unwrap_or(-1))
                        }
                        Ok(None) => None,
                        Err(_) => {
                            guard.child = None;
                            guard.child_stdin = None;
                            guard.active_build_id = None;
                            guard.precompile_progress = None;
                            guard.precompile_skipped = false;
                            Some(-1)
                        }
                    }
                } else {
                    break;
                }
            };
            if let Some(code) = exited {
                let _ = app_watch.emit(
                    "precompile-progress",
                    PrecompileProgress {
                        done: 0,
                        total: 0,
                        failed: 0,
                        active: false,
                        skipped: false,
                    },
                );
                let _ = app_watch.emit("runner-exit", code);
                break;
            }
        }
    });

    Ok(format!(
        "Launched {} ({})",
        build.title, settings.console_profile
    ))
}

pub async fn run_gpu_probe(app: AppHandle, settings: &LauncherSettings) -> Result<(), String> {
    let Some(runner) = discover_strata_cli(&settings.runner_override) else {
        return Err(
            "strata-cli.exe not found. Build it with `cargo build -p strata-cli` first."
                .to_string(),
        );
    };
    let mut cmd = Command::new(&runner);
    cmd.arg("probe")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if !settings.gpu_adapter.trim().is_empty() {
        cmd.env("STRATA_GPU_ADAPTER", settings.gpu_adapter.trim());
    }
    let output = cmd
        .output()
        .await
        .map_err(|e| format!("Failed running probe: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    for line in stdout.lines() {
        let _ = app.emit("runner-log", line.to_string());
    }
    for line in stderr.lines() {
        let _ = app.emit("runner-log", format!("[stderr] {line}"));
    }
    Ok(())
}

pub async fn skip_precompile(
    app: AppHandle,
    state: Arc<Mutex<RunnerState>>,
) -> Result<bool, String> {
    let (mut stdin_opt, had_running, final_progress) = {
        let mut guard = state.lock().map_err(|_| "Runner lock poisoned")?;
        let running = guard.child.is_some();
        guard.precompile_skipped = true;
        let progress = match guard.precompile_progress.take() {
            Some(mut p) => {
                p.active = false;
                p.skipped = true;
                p
            }
            None => PrecompileProgress {
                done: 0,
                total: 0,
                failed: 0,
                active: false,
                skipped: true,
            },
        };
        guard.precompile_progress = Some(progress.clone());
        (guard.child_stdin.take(), running, progress)
    };

    if let Some(ref mut stdin) = stdin_opt {
        let _ = stdin.write_all(b"skip\n").await;
        let _ = stdin.flush().await;
    }

    if let Ok(mut guard) = state.lock() {
        if guard.child.is_some() {
            guard.child_stdin = stdin_opt;
        }
    }

    let _ = app.emit("precompile-progress", final_progress);
    if had_running {
        let _ = app.emit(
            "runner-log",
            "[strata] Precompile skip requested.".to_string(),
        );
    }
    Ok(had_running)
}

pub async fn stop_build(state: Arc<Mutex<RunnerState>>) -> Result<(), String> {
    let mut child_opt = {
        let mut guard = state.lock().map_err(|_| "Runner lock poisoned")?;
        guard.active_build_id = None;
        guard.child_stdin = None;
        guard.precompile_progress = None;
        guard.precompile_skipped = false;
        guard.child.take()
    };
    if let Some(ref mut child) = child_opt {
        let _ = child.kill().await;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_precompile_line_active() {
        let p = parse_precompile_line("precompile 42 120 3").expect("should parse");
        assert_eq!(
            p,
            PrecompileProgress {
                done: 42,
                total: 120,
                failed: 3,
                active: true,
                skipped: false,
            }
        );
    }

    #[test]
    fn parse_precompile_line_complete() {
        let p = parse_precompile_line("  PRECOMPILE 120 120 0  ").expect("should parse");
        assert_eq!(
            p,
            PrecompileProgress {
                done: 120,
                total: 120,
                failed: 0,
                active: false,
                skipped: false,
            }
        );
    }

    #[test]
    fn parse_precompile_line_ignores_non_matching() {
        assert!(parse_precompile_line("[strata] launched").is_none());
        assert!(parse_precompile_line("precompile bad 10 0").is_none());
        assert!(parse_precompile_line("precompile 10 20").is_none());
    }
}
