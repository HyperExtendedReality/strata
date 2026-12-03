# Launcher and runtime setup

Run `pwsh -File scripts/launcher.ps1 -Check` for a read-only report of the selected runner, data volume, memory budget and available presets. Run the same command without `-Check` to open the Windows launcher. It can stop a running operation, show hardware probe output and warm previously recorded pipelines.

## Settings and directories

Windows launcher settings default to `%LOCALAPPDATA%\Strata\Launcher`. `-DataRoot` relocates the launcher library and per-title data. `-CacheRoot` relocates shader and pipeline caches independently. If the settings file is invalid, the launcher loads its previous backup when available. Save operations update the JSON file atomically.

The automatic preset uses Memory Light when dedicated VRAM is 6 GiB or less or system RAM is 16 GiB or less. Memory Light defaults to a 4 GiB mirror budget. Balanced leaves that budget to the runner. Max FPS enables uncapped host presentation. Per-title VRAM selections take precedence over the automatic budget. Inspect the resolved preset and exact argument array before running a title.

```powershell
./scripts/launcher.ps1 -Runner C:\Strata\strata-cli.exe -Plan ./profile.json
```

Use the Profiles menu to import or export individual settings. A profile can contain `exe`, `runner`, `console`, `output`, `vram`, `offline`, `uncapped` and `preset`. Paths to executables must be absolute. The headless plan reads the settings and detects hardware without launching the runner. Its JSON object carries `protocolVersion`, the resolved executable, exact arguments, environment overrides and preset. The launcher normalizes process completion to a versioned result with an action, state, exit code and captured output. Warm-up progress comes from the runner's `--progress-json` stream.

## Runtime checks

| Area | Preflight |
|---|---|
| Vulkan | Run `strata-cli probe` and inspect adapter capabilities. Run `strata-cli smoke --require-gpu` to require offscreen GPU work. |
| Shader compilation | Use `slangc -version` and `spirv-val --version` in build and verification environments. |
| Shader cache | Run `strata-cli shader-fingerprint` to identify the compiler generation. Run `strata-cli clear-cache` with the same `STRATA_CACHE_DIR` to rebuild derived caches. Set `--stall-secs` on `strata-cli warm <cache-dir>` to quarantine a stalled recipe. |
| Opus | Use `STRATA_OPUS_BACKEND=libopus` with `STRATA_OPUS_DIR` for an explicitly selected host library. Windows also supports selecting Media Foundation where available. |
| Input | Check device discovery and mappings under native Windows. Verify hot-plug, focus recovery and rumble against a specific controller and transport. |
| Temporal GPU providers | Run `strata-cli probe` for Vulkan device features. Provider SDK availability and guest dispatch need separate execution checks. |

## Linux and external runners

Native Linux uses the unpacked `strata-cli` with `bash scripts/launch_linux.sh /absolute/path/to/original-fixture.exe`. The source wrapper can also build and launch via Cargo. Use `strata-cli smoke --require-gpu` to verify native offscreen Vulkan. Guest window, input, audio and saves need their own fixtures.

Run `bash scripts/check-host-runners.sh` to find Wine and print its version. Pass the path to a selected Proton executable to inspect its installation and version metadata. Run external tests in separate local prefixes, and record the exact runner, Vulkan driver and fixture for each observation.

| Path | Required verification |
|---|---|
| Native Linux | Offscreen Vulkan plus native PE loader, presentation and teardown fixtures |
| Wine | Availability and version preflight, then fixture launch, present, save and exit in a dedicated Wine prefix |
| Proton | Availability and version preflight, then the same fixture in a dedicated Steam compatibility data directory |

## Offline diagnostics

Pass explicitly selected logs to `scripts/support-bundle.ps1` to generate a ZIP containing severity counts and a numbered input inventory. It omits original text, file names, paths and environment variables. Use the Windows `strata-cli save export` command separately for a private save archive containing actual save bytes. See [release verification](../VERIFY.md) for archive checks and runner rollback.

## Source references and reproduction

Strata's implementation uses its own PowerShell process and package code. Sibling sources served as behavior references. The repository audit lists source locations for all sibling reviews. Each reference below records the evidence used for the launcher work.

| Work | Sibling reference | Local license file | Reproduction and observed result |
|---|---|---|---|
| Runner lifecycle and profile plans | XSEmu `docs/launcher-protocol.md` and `launcher/tests` | `XSEmu/LICENSE` | Windows headless fixture exercised argument passing, preset choice, damaged-library recovery, logs, warm progress, failure and cancellation. |
| Portable release packaging | cool_fox release verification and klbf-lab `docs/klbf/VERIFY.md` | `cool_fox/LICENSE` and `klbf-lab/LICENSE` | Windows headless fixture verified ZIP members, selected installed runners, ignored an incomplete staging directory, rolled back and rejected archive tampering. Native Linux runner execution and the GitHub attestation workflow require separate runs. |
| Local support summary | RAZDA4A-XEN `collect_logs.bat` and strata reporting | `RAZDA4A-XEN/LICENSE` and `strata/LICENSE.md` | An original headless fixture confirmed severity counts and omission of test paths and credential-like log contents. |
| External runner preflight | strata `docs/linux-proton.md` | `strata/LICENSE` | Linux host runner discovery and guest lifecycle remain to be exercised with installed Wine and Proton. |
