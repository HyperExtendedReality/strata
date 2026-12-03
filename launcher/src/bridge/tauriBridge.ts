import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { open } from '@tauri-apps/plugin-dialog';
import {
  DEFAULT_SETTINGS,
  type GameBuild,
  type LauncherSettings,
  type RunnerStatus,
} from '../types';

export function isTauriRuntime(): boolean {
  return typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;
}

export async function minimizeWindow(): Promise<void> {
  if (isTauriRuntime()) await getCurrentWindow().minimize();
}

export async function toggleMaximizeWindow(): Promise<void> {
  if (isTauriRuntime()) await getCurrentWindow().toggleMaximize();
}

export async function closeWindow(): Promise<void> {
  if (isTauriRuntime()) await getCurrentWindow().close();
}

export async function pickBuildFolder(): Promise<string | null> {
  if (isTauriRuntime()) {
    const selected = await open({
      directory: true,
      multiple: false,
      title: 'Select Unpacked Game Build Folder',
    });
    return typeof selected === 'string' ? selected : null;
  }
  const name = window.prompt('Browser preview — enter a game build folder name:', 'SampleTitle');
  return name && name.trim() ? `C:\\Games\\${name.trim()}` : null;
}

export async function getBuilds(): Promise<GameBuild[]> {
  if (isTauriRuntime()) return invoke<GameBuild[]>('get_builds');
  return [];
}

export async function loadGameBuild(folderPath: string): Promise<GameBuild> {
  if (isTauriRuntime()) return invoke<GameBuild>('load_game_build', { folderPath });
  const title = folderPath.split(/[\\/]/).filter(Boolean).pop() ?? 'Sample Build';
  return {
    id: `preview_${Date.now()}`,
    title,
    folderPath,
    exePath: `${folderPath}\\${title}.exe`,
    candidateExes: [`${folderPath}\\${title}.exe`],
    addedAt: Math.floor(Date.now() / 1000),
    lastPlayedAt: null,
  };
}

export async function selectBuildExe(id: string, exePath: string): Promise<GameBuild> {
  return invoke<GameBuild>('select_build_exe', { id, exePath });
}

export async function deleteBuild(id: string): Promise<void> {
  if (isTauriRuntime()) await invoke('delete_build', { id });
}

export async function getSettings(): Promise<LauncherSettings> {
  if (isTauriRuntime()) return invoke<LauncherSettings>('get_settings');
  return { ...DEFAULT_SETTINGS };
}

export async function saveLauncherSettings(settings: LauncherSettings): Promise<LauncherSettings> {
  if (isTauriRuntime()) return invoke<LauncherSettings>('save_launcher_settings', { settings });
  return settings;
}

export async function launchBuild(id: string): Promise<string> {
  if (isTauriRuntime()) return invoke<string>('launch_build', { id });
  return `Preview mode: launched ${id}`;
}

export async function stopBuild(): Promise<void> {
  if (isTauriRuntime()) await invoke('stop_build');
}

export async function probeGpu(): Promise<void> {
  if (isTauriRuntime()) await invoke('probe_gpu');
}

export async function getRunnerStatus(): Promise<RunnerStatus> {
  if (isTauriRuntime()) return invoke<RunnerStatus>('get_runner_status');
  return { running: false, activeBuildId: null, runnerPath: 'Browser Preview' };
}

export async function onRunnerLog(cb: (line: string) => void): Promise<() => void> {
  if (!isTauriRuntime()) return () => {};
  return listen<string>('runner-log', (e) => cb(e.payload));
}

export async function onRunnerExit(cb: (code: number) => void): Promise<() => void> {
  if (!isTauriRuntime()) return () => {};
  return listen<number>('runner-exit', (e) => cb(e.payload));
}

export async function getReadinessChecks(agilitySdkDir?: string): Promise<unknown[]> {
  if (isTauriRuntime()) return invoke<unknown[]>('get_readiness_checks', { agilitySdkDir: agilitySdkDir ?? null });
  return [];
}

export async function getIdleWarmStatus(onAcPower?: boolean): Promise<unknown> {
  if (isTauriRuntime()) return invoke<unknown>('get_idle_warm_status', { onAcPower: onAcPower ?? null });
  return { enabled: true, onAcPower: true, active: false, warmedPipelines: 0, totalPipelines: 0, pausedReason: null };
}

export async function getSdkComponents(sdkRoot: string): Promise<unknown[]> {
  if (isTauriRuntime()) return invoke<unknown[]>('get_sdk_components', { sdkRoot });
  return [];
}

export async function rollbackSdkComponent(sdkRoot: string, componentId: string, targetVersion: string): Promise<string> {
  if (isTauriRuntime()) return invoke<string>('rollback_sdk_component', { sdkRoot, componentId, targetVersion });
  return `Preview mode: rolled back ${componentId} to ${targetVersion}`;
}

export async function getIsolatedAmdDriverCache(cacheRoot: string): Promise<string> {
  if (isTauriRuntime()) return invoke<string>('get_isolated_amd_driver_cache', { cacheRoot });
  return `${cacheRoot}/driver-cache/amd`;
}

export async function getDiscordPresence(activeTitle?: string): Promise<unknown> {
  if (isTauriRuntime()) return invoke<unknown>('get_discord_presence', { activeTitle: activeTitle ?? null });
  return { enabled: false, state: 'Idle in Launcher', details: 'Preview', largeImageKey: 'strata_logo', ipcConnected: false };
}

export async function checkLauncherUpdates(): Promise<unknown> {
  if (isTauriRuntime()) return invoke<unknown>('check_launcher_updates');
  return { currentVersion: '0.1.0', latestVersion: '0.1.0', updateAvailable: false, coreLatestVersion: '0.1.0', coreUpdateAvailable: false, releaseUrl: '' };
}

export async function getLoadingStreamStatus(): Promise<unknown> {
  if (isTauriRuntime()) return invoke<unknown>('get_loading_stream_status');
  return { activeArchive: 'none', directstorageMbS: 0, pipelinesHydrated: 0, pipelinesTotal: 0, audioAutoMuted: true, f3PeekAvailable: true };
}
