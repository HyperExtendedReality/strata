#!/usr/bin/env python3
"""Generates a Markdown leaderboard from verified BM-v1 benchmark reports (#53)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "bench_check", Path(__file__).resolve().parent / "bench-check.py"
)
_bench_check = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_bench_check)


def build_leaderboard(paths: list[Path]) -> str:
    rows = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if _bench_check.verify_report(data):
            continue
        rows.append(data)
    rows.sort(key=lambda r: float(r["avg_fps"]), reverse=True)
    lines = [
        "| Rank | GPU | Avg FPS | 1% Low FPS | Frames | SHA-256 (short) |",
        "| ---: | --- | ------: | ---------: | -----: | --------------- |",
    ]
    for idx, r in enumerate(rows, 1):
        lines.append(
            f"| {idx} | {r['gpu']} | {float(r['avg_fps']):.2f} | "
            f"{float(r['one_pct_low_fps']):.2f} | {r['frame_count']} | `{r['sha256'][:12]}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: bench-board.py <report1.json> [report2.json ...]", file=sys.stderr)
        return 2
    print(build_leaderboard([Path(a) for a in argv[1:]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
