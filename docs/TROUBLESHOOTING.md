# Strata Troubleshooting Guide

All checks below use local, reproducible commands with zero network telemetry.

## Preflight Checks

| Area | Command | Expected healthy result |
|---|---|---|
| Vulkan & GPU | `strata-cli smoke --require-gpu` | `"status": "passed"` on target adapter |
| Shader compiler | `strata-cli shader-fingerprint` | Prints deterministic compiler version hash |
| Config & runtimes | `strata-cli config` | Reports active `data_dir`, `cache_dir`, and optional runtime DLL status |
| Launcher & packaging | `pwsh -NoProfile -File scripts/test-launcher.ps1` | All launcher, release, and support-bundle fixtures pass |
| Switch drift | `cargo xtask switches` | Exits 0 (documented `STRATA_*` switches match source) |

## Common Failure Modes

### 1. Missing Vulkan 1.3+ Adapter or Validation Errors
- Run `strata-cli smoke --require-gpu` to verify adapter enumeration and memory budget.
- Select a specific GPU with `STRATA_GPU_ADAPTER=<index|name|vid:did>`.
- Set `STRATA_SERIAL_LISTS=1` to isolate multi-queue/parallel command-list issues.

### 2. Shader Cache Corruption or Driver Update Stalls
- Shader and Vulkan pipeline caches are keyed by `(vendor_id, device_id, driver_version, pipeline_cache_uuid, compiler_version)`.
- Clear caches via `strata-cli clear-cache` or delete `%LOCALAPPDATA%\Strata\Cache` (custom `-CacheRoot`).
- Pre-warm pipelines before launching with `strata-cli warm --progress-json`.

### 3. Low-Memory (4–8 GB VRAM / 16 GB RAM) Systems
- Select the **Memory Light** preset in `scripts/launcher.ps1` or set `runtime.memory_profile = "light"` (or `"very_light"`) in `strata.toml`.
- On 16 GB RAM Windows hosts, verify pagefile sizing with `scripts/pagefile_16gb_ram.ps1`.
- Override VRAM budget explicitly with `gpu.vram_budget_gib` in `strata.toml`.

### 4. Controller / Input Issues
- XInput controllers load `xinput1_4.dll` from `System32` only; DualShock 4 and DualSense controllers use HID hot-plug scanning.
- If input continues while unfocused, verify `BackgroundBehavior` settings; stop-time rumble cleanup runs automatically on exit and crash.

### 5. Collecting a Redacted Support Bundle
- Run `pwsh -NoProfile -File scripts/support-bundle.ps1 -Log <path> -Out <zip>`.
- By default, user paths, filenames, and environment variables are stripped; only allowlisted severity summaries are archived.
