#!/usr/bin/env python3
"""CI gate: verify every STRATA_* environment switch in crates/ is documented in docs/switches.md."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

SWITCH_RE = re.compile(r'"(STRATA_[A-Z0-9_]+)"')
DOC_RE = re.compile(r"`(STRATA_[A-Z0-9_]+)`")


def scan_code_switches(crates_dir: pathlib.Path) -> set[str]:
    found: set[str] = set()
    for rs_file in crates_dir.rglob("*.rs"):
        text = rs_file.read_text(encoding="utf-8", errors="ignore")
        found.update(SWITCH_RE.findall(text))
    return found


def scan_doc_switches(doc_path: pathlib.Path) -> set[str]:
    if not doc_path.is_file():
        return set()
    return set(DOC_RE.findall(doc_path.read_text(encoding="utf-8", errors="ignore")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any STRATA_* switch is undocumented.")
    parser.add_argument("--list", action="store_true", help="Print all discovered STRATA_* switches.")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent)
    args = parser.parse_args()

    code_switches = scan_code_switches(args.root / "crates")
    if args.list:
        for name in sorted(code_switches):
            print(name)
        return 0

    doc_switches = scan_doc_switches(args.root / "docs" / "switches.md")
    missing = sorted(code_switches - doc_switches)
    if missing:
        print("ERROR: Undocumented STRATA_* switches found in crates/:", file=sys.stderr)
        for name in missing:
            print(f"  - {name}", file=sys.stderr)
        return 1 if args.check else 0

    print(f"[OK] All {len(code_switches)} STRATA_* switches are documented in docs/switches.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
