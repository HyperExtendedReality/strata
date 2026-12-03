#!/usr/bin/env python3
"""Compare chronological A/B/B/A benchmark blocks using run-level FPS."""

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


def load_arm_fps(csv_paths: list[Path]) -> list[float]:
    means = []
    for path in csv_paths:
        samples = []
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "frame_ms" not in reader.fieldnames:
                raise ValueError(f"missing frame_ms column in {path}")
            for row in reader:
                try:
                    value = float(row["frame_ms"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid frame_ms in {path}") from exc
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"frame_ms must be positive and finite in {path}")
                samples.append(value)
        if not samples:
            raise ValueError(f"no frame_ms rows in {path}")
        means.append(1000.0 / statistics.fmean(samples))
    return means


def compare_abba(arm_a: list[float], arm_b: list[float], min_pairs: int = 6) -> dict:
    """Compare A and B in chronological arm order; each two pairs form a block.

    The caller must independently establish A,B,B,A ordering. Each ABBA block
    is one experimental unit; frame observations are not independent samples.
    """
    if min_pairs < 2 or min_pairs % 2:
        raise ValueError("min_pairs must be a positive even number of at least 2")
    if len(arm_a) != len(arm_b) or len(arm_a) < min_pairs or len(arm_a) % 2:
        raise ValueError(f"ABBA requires equal, even run counts of at least {min_pairs} per arm")
    if any(not math.isfinite(x) or x <= 0 for x in (*arm_a, *arm_b)):
        raise ValueError("run FPS must be positive and finite")
    blocks = [(statistics.fmean(arm_b[i:i+2]) - statistics.fmean(arm_a[i:i+2]))
              for i in range(0, len(arm_a), 2)]
    positive = sum(x > 0 for x in blocks)
    negative = sum(x < 0 for x in blocks)
    n = positive + negative
    # Exact two-sided sign test: no normal approximation or assumed variance.
    p_value = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / (2 ** n)) if n else 1.0
    mean_a, mean_b = statistics.fmean(arm_a), statistics.fmean(arm_b)
    return {
        "pairs": len(arm_a), "abba_blocks": len(blocks),
        "mean_a_fps": round(mean_a, 3), "mean_b_fps": round(mean_b, 3),
        "delta_fps": round(mean_b - mean_a, 3),
        "delta_pct": round((mean_b - mean_a) / mean_a * 100, 2),
        "block_delta_fps": [round(x, 3) for x in blocks],
        "test": "two-sided exact sign test on ABBA block deltas",
        "p_value": p_value, "significant": p_value <= 0.05,
    }


def ordered_runs(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    """Validate harness-generated sequence names; names are claims, not provenance."""
    if len(paths) % 4 or not paths:
        raise ValueError("run list must consist of complete ABBA blocks")
    seen = set()
    a, b = [], []
    for index, path in enumerate(paths, 1):
        resolved = path.resolve()
        if resolved in seen:
            raise ValueError(f"duplicate run: {path}")
        seen.add(resolved)
        match = re.fullmatch(r"run_(\d+)_([AB])\.csv", path.name, re.IGNORECASE)
        expected = "ABBA"[(index - 1) % 4]
        if not match or int(match.group(1)) != index or match.group(2).upper() != expected:
            raise ValueError(f"expected run {index} arm {expected}, got {path}")
        (a if expected == "A" else b).append(path)
    return a, b


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare chronological ABBA benchmark CSV runs")
    ap.add_argument("--runs", nargs="+", type=Path, required=True,
                    help="Chronological run_NN_A/B.csv files in ABBA order")
    ap.add_argument("--min-pairs", type=int, default=6)
    args = ap.parse_args()
    try:
        a, b = ordered_runs(args.runs)
        result = compare_abba(load_arm_fps(a), load_arm_fps(b), args.min_pairs)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
