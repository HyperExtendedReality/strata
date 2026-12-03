#!/usr/bin/env bash
# Launch Strata under Linux / Proton with isolated driver cache and recommended Vulkan env.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export STRATA_HOME="${STRATA_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/strata}"
export AMD_VK_PIPELINE_CACHE_PATH="${STRATA_HOME}/driver-cache"
export MESA_SHADER_CACHE_DIR="${STRATA_HOME}/driver-cache"
export PROTON_ENABLE_NVAPI="${PROTON_ENABLE_NVAPI:-1}"
export PROTON_HIDE_NVIDIA_GPU="${PROTON_HIDE_NVIDIA_GPU:-0}"
export VKD3D_CONFIG="${VKD3D_CONFIG:-dxr11}"

mkdir -p "${STRATA_HOME}/driver-cache" "${STRATA_HOME}/saves" "${STRATA_HOME}/logs"

# LINUX-WINE-WRITE-WATCH-CHECK (Item 7.8)
KREL="$(uname -r 2>/dev/null || echo 0.0)"
KMAJ="$(echo "$KREL" | cut -d. -f1)"
KMIN="$(echo "$KREL" | cut -d. -f2)"
if [[ "${KMAJ:-0}" -lt 6 ]] || { [[ "${KMAJ:-0}" -eq 6 ]] && [[ "${KMIN:-0}" -lt 7 ]]; }; then
  echo "[WARN] LINUX-WINE-WRITE-WATCH-CHECK: kernel ${KREL} < 6.7 lacks fast PAGEMAP_SCAN; write-watch falls back to slow signal handling." >&2
fi
if command -v wine >/dev/null 2>&1; then
  WVER="$(wine --version 2>/dev/null | sed -E 's/^wine-([0-9]+\.[0-9]+).*/\1/' || echo 0.0)"
  WMAJ="$(echo "$WVER" | cut -d. -f1)"
  WMIN="$(echo "$WVER" | cut -d. -f2)"
  if [[ "${WMAJ:-0}" -lt 10 ]] || { [[ "${WMAJ:-0}" -eq 10 ]] && [[ "${WMIN:-0}" -lt 7 ]]; }; then
    echo "[WARN] LINUX-WINE-WRITE-WATCH-CHECK: Wine ${WVER} < 10.7 falls back to slow signal-based write-watch." >&2
  fi
fi

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <path-to-title.exe> [extra strata-cli run args...]" >&2
  exit 1
fi

TITLE_EXE="$1"
shift

STRATA_BIN="${STRATA_BIN:-${STRATA_ROOT}/target/release/strata-cli}"
if [[ ! -x "${STRATA_BIN}" ]]; then
  echo "[INFO] strata-cli not found at ${STRATA_BIN}, building release binary..."
  cargo build --release -p strata-cli --manifest-path "${STRATA_ROOT}/Cargo.toml"
fi

exec "${STRATA_BIN}" run "${TITLE_EXE}" --window "$@"
