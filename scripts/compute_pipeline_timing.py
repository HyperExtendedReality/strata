#!/usr/bin/env python3
"""Summarizes compute/graphics pipeline compilation timings from Strata logs (Item 7.13)."""

import argparse
import json
import re
from pathlib import Path

LINE_RE = re.compile(r"pipeline.*?(?P<ms>\d+(?:\.\d+)?)\s*ms", re.IGNORECASE)


def summarize_timings(log_path: Path) -> dict:
    vals: list[float] = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE_RE.search(line)
        if m:
            vals.append(float(m.group("ms")))
    vals.sort()
    n = len(vals)
    return {
        "count": n,
        "total_ms": round(sum(vals), 3),
        "p50_ms": round(vals[n // 2], 3) if n else 0.0,
        "p95_ms": round(vals[int(n * 0.95)], 3) if n else 0.0,
        "max_ms": round(vals[-1], 3) if n else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize pipeline compilation timings")
    ap.add_argument("log", type=Path)
    args = ap.parse_args()
    print(json.dumps(summarize_timings(args.log), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
