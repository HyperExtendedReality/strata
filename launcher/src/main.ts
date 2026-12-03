import './styles.css';
import {
  closeWindow,
  deleteBuild,
  getBuilds,
  getRunnerStatus,
  getSettings,
  launchBuild,
  loadGameBuild,
  minimizeWindow,
  onRunnerExit,
  onRunnerLog,
  pickBuildFolder,
  probeGpu,
  saveLauncherSettings,
  selectBuildExe,
  stopBuild,
  toggleMaximizeWindow,
} from './bridge/tauriBridge';
import {
  DEFAULT_SETTINGS,
  migrateSavedSettings,
  type GameBuild,
  type LauncherSettings,
} from './types';
import { applyLocaleDirection, detectSystemLocale, setLocale } from './i18n';

async function bootstrap(): Promise<void> {
  const runnerBadge = document.getElementById('runner-badge')!;
  const statusText = document.getElementById('status-text')!;
  const buildsList = document.getElementById('builds-list')!;
  const buildsCount = document.getElementById('builds-count')!;
  const consoleOutput = document.getElementById('console-output')!;
  const btnStopActive = document.getElementById('btn-stop-active') as HTMLButtonElement;
  const settingsDialog = document.getElementById('settings-dialog') as HTMLDialogElement;
  const settingsForm = document.getElementById('settings-form') as HTMLFormElement;

  let builds: GameBuild[] = [];
  let settings: LauncherSettings = { ...DEFAULT_SETTINGS };
  let activeBuildId: string | null = null;
  let logs: string[] = [];

  const setStatus = (msg: string) => {
    statusText.textContent = msg;
  };

  const appendLog = (line: string) => {
    logs.push(line);
    if (logs.length > 500) logs = logs.slice(-500);
    consoleOutput.textContent = logs.join('\n');
    consoleOutput.scrollTop = consoleOutput.scrollHeight;
  };

  const refreshRunnerStatus = async () => {
    const st = await getRunnerStatus();
    activeBuildId = st.running ? (st.activeBuildId ?? null) : null;
    btnStopActive.hidden = !st.running;
    if (st.runnerPath) {
      runnerBadge.textContent = st.running ? 'Running' : 'strata-cli ready';
      runnerBadge.classList.add('ready');
    } else {
      runnerBadge.textContent = 'strata-cli not built';
      runnerBadge.classList.remove('ready');
    }
  };

  const renderBuilds = () => {
    buildsCount.textContent = `${builds.length} loaded`;
    buildsList.innerHTML = '';

    if (builds.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.innerHTML = `
        <p>No game builds loaded yet. Click <strong>Load Game Build</strong> to select an unpacked game folder.</p>
      `;
      const cta = document.createElement('button');
      cta.type = 'button';
      cta.className = 'primary-btn';
      cta.textContent = '+ Load Game Build';
      cta.addEventListener('click', () => void handleLoadBuild());
      empty.appendChild(cta);
      buildsList.appendChild(empty);
      return;
    }

    for (const b of builds) {
      const isRunning = activeBuildId === b.id;
      const card = document.createElement('article');
      card.className = isRunning ? 'build-card running' : 'build-card';

      const info = document.createElement('div');
      info.className = 'build-info';
      const title = document.createElement('h2');
      title.className = 'build-title';
      title.textContent = b.title;
      const pathEl = document.createElement('p');
      pathEl.className = 'build-path';
      pathEl.textContent = b.folderPath;
      info.append(title, pathEl);

      const actions = document.createElement('div');
      actions.className = 'build-actions';

      if (b.candidateExes.length > 1) {
        const sel = document.createElement('select');
        sel.className = 'build-exe-select';
        sel.setAttribute('aria-label', `Select executable for ${b.title}`);
        for (const exe of b.candidateExes) {
          const opt = document.createElement('option');
          opt.value = exe;
          opt.textContent = exe.split(/[\\/]/).pop() ?? exe;
          opt.selected = exe === b.exePath;
          sel.appendChild(opt);
        }
        sel.addEventListener('change', async () => {
          await selectBuildExe(b.id, sel.value);
          builds = await getBuilds();
          renderBuilds();
        });
        actions.appendChild(sel);
      }

      const playBtn = document.createElement('button');
      playBtn.type = 'button';
      playBtn.className = isRunning ? 'danger-btn' : 'primary-btn';
      playBtn.textContent = isRunning ? 'Stop' : 'Launch';
      playBtn.addEventListener('click', async () => {
        if (isRunning) {
          await stopBuild();
          await refreshRunnerStatus();
          renderBuilds();
          setStatus(`Stopped ${b.title}.`);
          return;
        }
        try {
          setStatus(`Launching ${b.title}…`);
          const msg = await launchBuild(b.id);
          appendLog(`[strata] ${msg}`);
          await refreshRunnerStatus();
          renderBuilds();
          setStatus(msg);
        } catch (err) {
          const msg = String(err);
          setStatus(msg);
          appendLog(`[error] ${msg}`);
        }
      });

      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'ghost-btn small-btn';
      removeBtn.textContent = 'Remove';
      removeBtn.addEventListener('click', async () => {
        if (isRunning) await stopBuild();
        await deleteBuild(b.id);
        builds = await getBuilds();
        await refreshRunnerStatus();
        renderBuilds();
        setStatus(`Removed ${b.title}.`);
      });

      actions.append(playBtn, removeBtn);
      card.append(info, actions);
      buildsList.appendChild(card);
    }
  };

  const handleLoadBuild = async () => {
    try {
      const folder = await pickBuildFolder();
      if (!folder) return;
      const build = await loadGameBuild(folder);
      builds = await getBuilds();
      renderBuilds();
      setStatus(`Loaded "${build.title}".`);
      appendLog(`[strata] Loaded build: ${build.title} (${build.exePath || 'no .exe found'})`);
    } catch (err) {
      setStatus(`Load failed: ${String(err)}`);
    }
  };

  // Series S upscale gating (7.10): grey out Upscale Quality on Series S profiles.
  const syncSeriesSUpscaleGate = () => {
    const consoleSel = document.getElementById('set-console') as HTMLSelectElement | null;
    const fsrSel = document.getElementById('set-fsr') as HTMLSelectElement | null;
    if (!consoleSel || !fsrSel) return;
    const isSeriesS = consoleSel.value === 'series-s';
    fsrSel.disabled = isSeriesS;
    fsrSel.title = isSeriesS
      ? 'Upscale quality is gated on Xbox Series S profiles (stock Series S resolution preserved).'
      : '';
  };

  // Populate settings form
  const populateSettingsForm = (s: LauncherSettings) => {
    (document.getElementById('set-gpu-adapter') as HTMLInputElement).value = s.gpuAdapter;
    (document.getElementById('set-output-res') as HTMLSelectElement).value = s.outputResolution;
    (document.getElementById('set-vram') as HTMLSelectElement).value = s.vramBudget;
    (document.getElementById('set-fsr') as HTMLSelectElement).value = s.fsr4k;
    const fgEl = document.getElementById('set-framegen') as HTMLSelectElement | null;
    if (fgEl) fgEl.value = s.frameGen;
    (document.getElementById('set-vsync') as HTMLSelectElement).value = s.vsync;
    (document.getElementById('set-uncapped') as HTMLInputElement).checked = s.uncappedPresent;
    (document.getElementById('set-console') as HTMLSelectElement).value = s.consoleProfile;
    (document.getElementById('set-offline') as HTMLInputElement).checked = s.offline;
    (document.getElementById('set-mods') as HTMLInputElement).checked = s.modsEnabled;
    (document.getElementById('set-no-prewarm') as HTMLInputElement).checked = s.noPrewarm;
    (document.getElementById('set-unimpl') as HTMLSelectElement).value = s.unimplementedPolicy;
    (document.getElementById('set-runner-override') as HTMLInputElement).value = s.runnerOverride;
    const sgdbEl = document.getElementById('set-sgdb-proxy') as HTMLInputElement | null;
    if (sgdbEl) sgdbEl.value = s.sgdbProxyUrl;
    (document.getElementById('set-hud') as HTMLInputElement).checked = s.hudOverlay;
    (document.getElementById('set-ambient') as HTMLInputElement).checked = s.ambientClamp;
    (document.getElementById('set-rayquery') as HTMLInputElement).checked = s.rayQuery;
    (document.getElementById('set-stacks') as HTMLInputElement).checked = s.stackDumps;
    syncSeriesSUpscaleGate();
  };

  const readSettingsForm = (): LauncherSettings => ({
    ...settings,
    gpuAdapter: (document.getElementById('set-gpu-adapter') as HTMLInputElement).value.trim(),
    outputResolution: (document.getElementById('set-output-res') as HTMLSelectElement).value,
    vramBudget: (document.getElementById('set-vram') as HTMLSelectElement).value,
    fsr4k: (document.getElementById('set-fsr') as HTMLSelectElement).value,
    frameGen:
      (document.getElementById('set-framegen') as HTMLSelectElement | null)?.value ?? 'off',
    vsync: (document.getElementById('set-vsync') as HTMLSelectElement).value,
    uncappedPresent: (document.getElementById('set-uncapped') as HTMLInputElement).checked,
    consoleProfile: (document.getElementById('set-console') as HTMLSelectElement).value,
    offline: (document.getElementById('set-offline') as HTMLInputElement).checked,
    modsEnabled: (document.getElementById('set-mods') as HTMLInputElement).checked,
    noPrewarm: (document.getElementById('set-no-prewarm') as HTMLInputElement).checked,
    unimplementedPolicy: (document.getElementById('set-unimpl') as HTMLSelectElement).value,
    runnerOverride: (document.getElementById('set-runner-override') as HTMLInputElement).value.trim(),
    sgdbProxyUrl:
      (document.getElementById('set-sgdb-proxy') as HTMLInputElement | null)?.value.trim() ??
      DEFAULT_SETTINGS.sgdbProxyUrl,
    hudOverlay: (document.getElementById('set-hud') as HTMLInputElement).checked,
    ambientClamp: (document.getElementById('set-ambient') as HTMLInputElement).checked,
    rayQuery: (document.getElementById('set-rayquery') as HTMLInputElement).checked,
    stackDumps: (document.getElementById('set-stacks') as HTMLInputElement).checked,
  });

  document.getElementById('set-console')?.addEventListener('change', syncSeriesSUpscaleGate);

  // Window controls
  document.getElementById('btn-win-min')?.addEventListener('click', () => void minimizeWindow());
  document.getElementById('btn-win-max')?.addEventListener('click', () => void toggleMaximizeWindow());
  document.getElementById('btn-win-close')?.addEventListener('click', () => void closeWindow());

  // Main actions
  document.getElementById('btn-load-build')?.addEventListener('click', () => void handleLoadBuild());
  document.getElementById('btn-settings')?.addEventListener('click', () => {
    populateSettingsForm(settings);
    settingsDialog.showModal();
  });
  document.getElementById('btn-probe')?.addEventListener('click', async () => {
    setStatus('Probing Vulkan GPU capabilities…');
    appendLog('[strata] Running `strata-cli probe`…');
    try {
      await probeGpu();
      setStatus('GPU probe complete.');
    } catch (err) {
      const msg = String(err);
      setStatus(msg);
      appendLog(`[error] ${msg}`);
    }
  });
  btnStopActive.addEventListener('click', async () => {
    await stopBuild();
    await refreshRunnerStatus();
    renderBuilds();
    setStatus('Stopped running build.');
  });
  document.getElementById('btn-clear-log')?.addEventListener('click', () => {
    logs = [];
    consoleOutput.textContent = '';
  });

  // Settings tabs
  document.querySelectorAll<HTMLButtonElement>('[data-tab]').forEach((tab) => {
    tab.addEventListener('click', () => {
      const target = tab.dataset.tab;
      document.querySelectorAll<HTMLButtonElement>('[data-tab]').forEach((t) => {
        const active = t.dataset.tab === target;
        t.classList.toggle('active', active);
        t.setAttribute('aria-selected', String(active));
      });
      document.querySelectorAll<HTMLElement>('[data-panel]').forEach((p) => {
        p.hidden = p.dataset.panel !== target;
      });
    });
  });

  settingsDialog.addEventListener('close', () => {
    settingsDialog.returnValue = '';
  });

  document.getElementById('btn-reset-settings')?.addEventListener('click', () => {
    populateSettingsForm({ ...DEFAULT_SETTINGS });
  });

  settingsForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    settings = await saveLauncherSettings(readSettingsForm());
    await refreshRunnerStatus();
    settingsDialog.close();
    setStatus('Settings saved.');
  });

  // Initial load
  builds = await getBuilds();
  settings = migrateSavedSettings(await getSettings());
  const initialLocale = detectSystemLocale();
  setLocale(initialLocale);
  applyLocaleDirection(initialLocale);
  await refreshRunnerStatus();
  renderBuilds();

  void onRunnerLog((line) => appendLog(line));
  void onRunnerExit(async (code) => {
    appendLog(`[strata] Process exited with code ${code}`);
    await refreshRunnerStatus();
    renderBuilds();
    setStatus(`Build exited (code ${code}).`);
  });
}

void bootstrap();
