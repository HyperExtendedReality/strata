#!/usr/bin/env bash
# Inspect installed compatibility runners without launching a guest or creating a prefix.
set -euo pipefail

if [ "$#" -gt 1 ]; then
    printf 'Usage: %s [path-to-proton]\n' "$0" >&2
    exit 2
fi

if command -v wine >/dev/null 2>&1; then
    if version="$(wine --version 2>/dev/null)" && [ -n "$version" ]; then
        printf 'Wine\tavailable\t%s\n' "$version"
    else
        printf 'Wine\tversion probe failed\n'
    fi
else
    printf 'Wine\tunavailable\n'
fi

proton="${1:-}"
if [ -z "$proton" ]; then
    printf 'Proton\tno installation selected\n'
elif [ ! -f "$proton" ] || [ ! -x "$proton" ]; then
    printf 'Proton\tunavailable or non-executable\n'
else
    version_file="$(dirname -- "$proton")/version"
    version='unknown version'
    if [ -f "$version_file" ]; then
        IFS= read -r version < "$version_file" || true
        version="${version:-unknown version}"
    fi
    printf 'Proton\tavailable\t%s\n' "$version"
fi
