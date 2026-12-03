#!/usr/bin/env bash
# Network-isolated, memory-capped headless Linux test runner (Item 58).
set -euo pipefail

MEM_MAX="${STRATA_LINUX_MEM_MAX:-12G}"
CMD=("$@")
if [ "${#CMD[@]}" -eq 0 ]; then
  CMD=(cargo xtask test-fast)
fi

if command -v systemd-run >/dev/null 2>&1 && command -v unshare >/dev/null 2>&1; then
  exec systemd-run --user --scope -p "MemoryMax=${MEM_MAX}" \
    unshare -rn -- "${CMD[@]}"
else
  exec "${CMD[@]}"
fi
