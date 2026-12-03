#!/usr/bin/env bash
set -euo pipefail

PREFIX="${STRATA_WINEPREFIX:-$HOME/.local/share/strata-wine}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "usage: $0 [--prefix DIR] [--dry-run]" >&2
      exit 2
      ;;
  esac
done

echo "Strata external host-runner setup (separate from native Linux Vulkan path)"
echo "  WINEPREFIX=$PREFIX"
echo "  VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-<system default>}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry run complete (no files modified)."
  exit 0
fi

if ! command -v wine >/dev/null 2>&1; then
  echo "error: wine not found in PATH; install Wine or pass a Proton path to scripts/check-host-runners.sh" >&2
  exit 1
fi

mkdir -p "$PREFIX"
WINEPREFIX="$PREFIX" WINEARCH=win64 wineboot --init
echo "Prefix initialized at $PREFIX"
