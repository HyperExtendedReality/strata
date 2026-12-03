export interface GameBuild {
  id: string;
  title: string;
  folderPath: string;
  exePath: string;
  candidateExes: string[];
  addedAt: number;
  lastPlayedAt?: number | null;
  runnerId?: string | null;
  coverArtUrl?: string | null;
}

export interface RunnerEntry {
  id: string;
  name: string;
  version: string;
  binaryPath: string;
  source: 'bundled' | 'community';
}

export interface LauncherSettings {
  gpuAdapter: string;
  outputResolution: string;
  vramBudget: 'Automatic' | '4' | '8' | '12' | '16' | string;
  fsr4k: 'off' | 'quality' | 'balanced' | 'performance' | string;
  frameGen: 'off' | 'dlss' | 'fsr' | 'lossless' | string;
  uncappedPresent: boolean;
  vsync: 'default' | 'on' | 'off' | string;
  consoleProfile: 'series-x' | 'series-s' | string;
  offline: boolean;
  modsEnabled: boolean;
  noPrewarm: boolean;
  unimplementedPolicy: 'trap' | 'zero' | 'notimpl' | string;
  hudOverlay: boolean;
  ambientClamp: boolean;
  rayQuery: boolean;
  stackDumps: boolean;
  runnerOverride: string;
  activeRunnerId: string;
  sgdbProxyUrl: string;
  locale: string;
}

export interface RunnerStatus {
  running: boolean;
  activeBuildId?: string | null;
  runnerPath?: string | null;
}

export const DEFAULT_SETTINGS: LauncherSettings = {
  gpuAdapter: '',
  outputResolution: '',
  vramBudget: 'Automatic',
  fsr4k: 'off',
  frameGen: 'off',
  uncappedPresent: false,
  vsync: 'default',
  consoleProfile: 'series-x',
  offline: true,
  modsEnabled: false,
  noPrewarm: false,
  unimplementedPolicy: 'trap',
  hudOverlay: false,
  ambientClamp: false,
  rayQuery: false,
  stackDumps: false,
  runnerOverride: '',
  activeRunnerId: 'bundled',
  sgdbProxyUrl: 'http://127.0.0.1:8787',
  locale: 'en',
};

const VRAM_MIGRATIONS: Record<string, string> = {
  auto: 'Automatic',
  automatic: 'Automatic',
  '4 gb': '4',
  '4 gib': '4',
  '8 gb': '8',
  '8 gib': '8',
  '12 gb': '12',
  '12 gib': '12',
  'high (12+ gb)': '12',
  '16 gb': '16',
  '16 gib': '16',
  'ultra (16+ gb)': '16',
};

const CONSOLE_MIGRATIONS: Record<string, string> = {
  'series x': 'series-x',
  'xbox series x': 'series-x',
  xsx: 'series-x',
  'series s': 'series-s',
  'xbox series s': 'series-s',
  xss: 'series-s',
};

const FRAMEGEN_MIGRATIONS: Record<string, string> = {
  none: 'off',
  disabled: 'off',
  'dlss fg': 'dlss',
  'dlss 3': 'dlss',
  'fsr 3': 'fsr',
  'fsr 4': 'fsr',
  'lossless scaling': 'lossless',
  'lossless scaling (start it yourself)': 'lossless',
};

/**
 * Migrates saved launcher settings across renamed option labels (7.10).
 */
export function migrateSavedSettings(
  raw: Partial<LauncherSettings> | null | undefined,
): LauncherSettings {
  const merged: LauncherSettings = { ...DEFAULT_SETTINGS, ...(raw ?? {}) };
  const vramKey = merged.vramBudget.trim().toLowerCase();
  if (vramKey in VRAM_MIGRATIONS) {
    merged.vramBudget = VRAM_MIGRATIONS[vramKey];
  }
  const consoleKey = merged.consoleProfile.trim().toLowerCase();
  if (consoleKey in CONSOLE_MIGRATIONS) {
    merged.consoleProfile = CONSOLE_MIGRATIONS[consoleKey];
  }
  const fgKey = merged.frameGen.trim().toLowerCase();
  if (fgKey in FRAMEGEN_MIGRATIONS) {
    merged.frameGen = FRAMEGEN_MIGRATIONS[fgKey];
  }
  return merged;
}
