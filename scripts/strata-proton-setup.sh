#!/usr/bin/env bash
# strata-proton-setup.sh — Linux / Proton environment helper for Strata.
# Configures Wine/Proton prefix overrides, DXVK/VKD3D-Proton cache paths,
# and vm.max_map_count recommendations for large title address spaces.
set -euo pipefail

PREFIX_DIR="${STRATA_PREFIX:-$HOME/.local/share/strata/proton-prefix}"
CACHE_DIR="${STRATA_CACHE:-$HOME/.cache/strata}"

mkdir -p "$PREFIX_DIR" "$CACHE_DIR/pipelines" "$CACHE_DIR/logs"

echo "[strata-proton] Prefix: $PREFIX_DIR"
echo "[strata-proton] Cache : $CACHE_DIR"

if [[ -r /proc/sys/vm/max_map_count ]]; then
    cur_maps=$(cat /proc/sys/vm/max_map_count)
    if (( cur_maps < 1048576 )); then
        echo "[strata-proton] WARNING: vm.max_map_count=$cur_maps (< 1048576)."
        echo "  Run: sudo sysctl -w vm.max_map_count=1048576"
    else
        echo "[strata-proton] vm.max_map_count=$cur_maps (OK)"
    fi
fi

cat <<EOF > "$CACHE_DIR/proton.env"
export WINEPREFIX="$PREFIX_DIR"
export VKD3D_SHADER_CACHE_PATH="$CACHE_DIR/pipelines"
export STRATA_LOG_DIR="$CACHE_DIR/logs"
export PROTON_ENABLE_NVAPI=1
export VKD3D_FEATURE_LEVEL=12_2
EOF

echo "[strata-proton] Wrote $CACHE_DIR/proton.env"
