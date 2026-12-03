# Strata Runtime Discovery & Data Paths

## App Data & Cache Locations

| Purpose | Default Windows Path | Override |
|---|---|---|
| Launcher state (`titles.json`) | `%LOCALAPPDATA%\Strata\Launcher` | `-DataRoot <dir>` |
| Title saves & VFS overlays | `%LOCALAPPDATA%\Strata\Data` | `paths.data_dir` in `strata.toml` |
| Shader & Vulkan pipeline cache | `%LOCALAPPDATA%\Strata\Cache` | `paths.cache_dir` / `-CacheRoot <dir>` |

Strata refuses to store runtime data or caches inside a Git repository checkout.

## Optional Runtime Discovery

Strata ships pure-Rust and Vulkan-native fallbacks for all core subsystems. Optional host or redistributable runtimes are discovered safely without CWD DLL planting:

| Subsystem | Default Built-in Path | Optional Runtime | Discovery Rule |
|---|---|---|---|
| Graphics | Raw Vulkan 1.3+ (`ash`) | — | System Vulkan ICD loader |
| Upscaling | Slang EASU + RCAS spatial pass | FidelityFX / Streamline / XeSS | Explicit SDK path or system search; falls back to spatial on unsupported devices |
| Audio (Opus) | Pure-Rust `opus-pure` (`STRATA_OPUS_BACKEND=native`) | `opus.dll` / `MSOpusDecoder.dll` | Explicit `STRATA_OPUS_BACKEND=libopus\|mf` |
| Audio (XMA2) | Pure-Rust `WmaProFrames` | — | Built-in |
| DirectStorage | Pure-Rust zlib + `bcpack-rs` | Redistributable `dstorage.dll` | Explicit path; unsupported compressed GDeflate tiles return `E_NOTIMPL` |
| Host Win32 DLLs | Strata HLE | System32 (`LOAD_LIBRARY_SEARCH_SYSTEM32`) | Simple DLL names never search CWD or title directory |
