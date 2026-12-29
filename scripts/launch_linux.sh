#!/usr/bin/env bash
# Turnkey Linux launcher for Strata (checks RLIMIT_NICE and notes 1 GiB desktop VRAM headroom).
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <path-to-unpacked-exe> [extra strata-cli run args...]" >&2
    exit 1
fi

NICE_LIMIT="$(ulimit -e 2>/dev/null || echo 0)"
if [ "${NICE_LIMIT}" = "0" ] || [ "${NICE_LIMIT}" = "unlimited" ]; then
    :
else
    echo "[strata] Note: RLIMIT_NICE=${NICE_LIMIT} (raise in /etc/security/limits.conf if worker deprioritization warns)" >&2
fi

# LINUX-WINE-WRITE-WATCH-CHECK (Item 7.8)
KREL="$(uname -r 2>/dev/null || echo 0.0)"
KMAJ="$(echo "$KREL" | cut -d. -f1)"
KMIN="$(echo "$KREL" | cut -d. -f2)"
if [ "${KMAJ:-0}" -lt 6 ] || { [ "${KMAJ:-0}" -eq 6 ] && [ "${KMIN:-0}" -lt 7 ]; }; then
    echo "[strata] WARNING (LINUX-WINE-WRITE-WATCH-CHECK): Linux kernel ${KREL} < 6.7 lacks fast PAGEMAP_SCAN; Wine write-watch will fall back to slow SIGSEGV signal handling." >&2
fi
if command -v wine >/dev/null 2>&1; then
    WVER="$(wine --version 2>/dev/null | sed -E 's/^wine-([0-9]+\.[0-9]+).*/\1/' || echo 0.0)"
    WMAJ="$(echo "$WVER" | cut -d. -f1)"
    WMIN="$(echo "$WVER" | cut -d. -f2)"
    if [ "${WMAJ:-0}" -lt 10 ] || { [ "${WMAJ:-0}" -eq 10 ] && [ "${WMIN:-0}" -lt 7 ]; }; then
        echo "[strata] WARNING (LINUX-WINE-WRITE-WATCH-CHECK): Wine ${WVER} < 10.7 falls back to slow signal-based write-watch; upgrade to Wine >= 10.7." >&2
    fi
fi

export RADV_PERFTEST="${RADV_PERFTEST:-localbos,gpl,nggc}"
export RADV_EXPERIMENTAL="${RADV_EXPERIMENTAL:-transfer_queue}"
export MESA_SHADER_CACHE_MAX_SIZE="${MESA_SHADER_CACHE_MAX_SIZE:-32G}"

echo "[strata] Launching with 1 GiB desktop VRAM headroom & offline-by-default networking..." >&2
if [ -x "$repo/strata-cli" ]; then
    exec "$repo/strata-cli" run "$@" --offline
fi
exec cargo run --manifest-path "$repo/Cargo.toml" --release -p strata-cli -- run "$@" --offline
