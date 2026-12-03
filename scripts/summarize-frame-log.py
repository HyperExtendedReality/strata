#!/usr/bin/env python3
"""Summarizes frame-time CSV logs into avg/p50/p95/p99 and stutter counts (Item 7.13)."""

import argparse
import csv
import json
from pathlib import Path


def summarize_frame_log(csv_path: Path) -> dict:
    ms_vals: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            raw = row.get("frame_ms") or row.get("ms")
            if raw:
                v = float(raw)
                if v > 0:
                    ms_vals.append(v)
    ms_vals.sort()
    n = len(ms_vals)
    avg = sum(ms_vals) / n if n else 0.0
    return {
        "frames": n,
        "avg_ms": round(avg, 3),
        "avg_fps": round(1000.0 / avg, 2) if avg > 0 else 0.0,
        "p50_ms": round(ms_vals[n // 2], 3) if n else 0.0,
        "p95_ms": round(ms_vals[int(n * 0.95)], 3) if n else 0.0,
        "p99_ms": round(ms_vals[int(n * 0.99)], 3) if n else 0.0,
        "gt_33ms": sum(1 for v in ms_vals if v > 33.333),
        "gt_50ms": sum(1 for v in ms_vals if v > 50.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize Strata frame-time CSV")
    ap.add_argument("csv", type=Path)
    args = ap.parse_args()
    print(json.dumps(summarize_frame_log(args.csv), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
