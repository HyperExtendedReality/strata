#!/usr/bin/env bash
set -euo pipefail

# Strata Turnkey Preset: Linux / Proton / Mesa RADV
# Supports both native Linux/Vulkan builds and Windows builds under Proton/Wine
# via automatic umu-run / wine64 detection and optional VKD3D override (Item #64).
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <path-to-title.exe> [extra args...]" >&2
  exit 1
fi

TITLE_EXE="$1"
shift

export STRATA_BORDERLESS="${STRATA_BORDERLESS:-1}"
export RADV_PERFTEST="${RADV_PERFTEST:-localbos,gpl,nggc}"
export RADV_EXPERIMENTAL="${RADV_EXPERIMENTAL:-transfer_queue}"
export MESA_SHADER_CACHE_MAX_SIZE="${MESA_SHADER_CACHE_MAX_SIZE:-32G}"
export WINEFSYNC="${WINEFSYNC:-1}"
export PROTON_USE_NTSYNC="${PROTON_USE_NTSYNC:-1}"

# Optional D3D12 VKD3D-Proton override when running Windows strata-cli.exe under Proton/Wine.
if [[ "${STRATA_USE_VKD3D_OVERRIDE:-0}" == "1" ]]; then
  export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:+${WINEDLLOVERRIDES};}d3d12,d3d12core=n"
  export VKD3D_FEATURE_LEVEL="${VKD3D_FEATURE_LEVEL:-12_2}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_LAUNCH="${SCRIPT_DIR}/../scripts/launch_linux.sh"

# If STRATA_WINDOWS_BIN is set (or native launcher is unavailable), auto-detect umu-run / wine64.
if [[ -n "${STRATA_WINDOWS_BIN:-}" ]]; then
  if command -v umu-run >/dev/null 2>&1; then
    exec umu-run "${STRATA_WINDOWS_BIN}" run "${TITLE_EXE}" "$@"
  elif command -v wine64 >/dev/null 2>&1; then
    exec wine64 "${STRATA_WINDOWS_BIN}" run "${TITLE_EXE}" "$@"
  elif command -v wine >/dev/null 2>&1; then
    exec wine "${STRATA_WINDOWS_BIN}" run "${TITLE_EXE}" "$@"
  else
    echo "Error: STRATA_WINDOWS_BIN is set but neither umu-run nor wine64/wine was found in PATH." >&2
    exit 1
  fi
fi

exec "${NATIVE_LAUNCH}" "${TITLE_EXE}" "$@"
