#!/usr/bin/env python3
"""Compare chronological A/B/B/A benchmark blocks using run-level FPS."""

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


def load_runs(csv_paths: list[Path], *, warmup_s: float = 0.0,
              min_duration_s: float = 0.0) -> list[tuple[float, float]]:
    if any(not math.isfinite(v) or v < 0 for v in (warmup_s, min_duration_s)):
        raise ValueError("warmup and minimum duration must be finite and nonnegative")
    runs = []
    for path in csv_paths:
        samples = []
        warmup_ms = 0.0
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "frame_ms" not in reader.fieldnames:
                raise ValueError(f"missing frame_ms column in {path}")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"duplicate CSV column in {path}")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"malformed CSV row {reader.line_num} in {path}")
                try:
                    value = float(row["frame_ms"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid frame_ms in {path}") from exc
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"frame_ms must be positive and finite in {path}")
                if warmup_ms < warmup_s * 1000:
                    warmup_ms += value
                    continue
                samples.append(value)
        if not samples:
            raise ValueError(f"no frame_ms rows remain after warmup in {path}")
        duration_ms = math.fsum(samples)
        if not math.isfinite(duration_ms) or duration_ms < min_duration_s * 1000:
            raise ValueError(f"measured duration is below the minimum or invalid in {path}")
        fps = len(samples) * 1000.0 / duration_ms
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"computed FPS is invalid in {path}")
        runs.append((fps, duration_ms / 1000.0))
    return runs


def load_arm_fps(csv_paths: list[Path], *, warmup_s: float = 0.0,
                 min_duration_s: float = 0.0) -> list[float]:
    return [fps for fps, _ in load_runs(csv_paths, warmup_s=warmup_s,
                                       min_duration_s=min_duration_s)]


def validate_durations(runs: list[tuple[float, float]], max_spread: float) -> None:
    """Bound measured duration spread relative to the shortest run."""
    if not math.isfinite(max_spread) or max_spread < 0:
        raise ValueError("maximum duration spread must be finite and nonnegative")
    durations = [duration for _, duration in runs]
    if not durations or any(not math.isfinite(d) or d <= 0 for d in durations):
        raise ValueError("measured durations must be positive and finite")
    if (max(durations) - min(durations)) / min(durations) > max_spread:
        raise ValueError("measured run durations exceed the allowed spread")


def median_confidence_interval(values: list[float], confidence: float = 0.95):
    """Distribution-free confidence interval for the median of ``values``.

    Uses order statistics: ``[x(k), x(n-k+1)]`` covers the population median
    with probability ``1 - 2 * P(Binomial(n, 1/2) <= k - 1)`` for independent,
    continuous observations. Returns ``(low, high, achieved)`` for the
    narrowest such interval reaching ``confidence``, or ``None`` when ``n`` is
    too small (fewer than 6 values for 95%). No normality or variance estimate
    is assumed, so zero-variance data yields a zero-width interval.
    """
    n = len(values)
    ordered = sorted(values)
    best = None
    for k in range(1, n // 2 + 1):
        tail = sum(math.comb(n, i) for i in range(k)) / (2 ** n)
        achieved = 1 - 2 * tail
        if achieved < confidence:
            break
        best = (ordered[k - 1], ordered[n - k], achieved)
    return best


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
    interval = median_confidence_interval(blocks)
    return {
        "schema_version": 2,
        "experimental_unit": "ABBA block (mean of 2 B runs minus mean of 2 A runs)",
        "pairs": len(arm_a), "abba_blocks": len(blocks),
        "tied_blocks": len(blocks) - n,
        "mean_a_fps": round(mean_a, 3), "mean_b_fps": round(mean_b, 3),
        "delta_fps": round(mean_b - mean_a, 3),
        "delta_pct": round((mean_b - mean_a) / mean_a * 100, 2),
        "block_delta_fps": [round(x, 3) for x in blocks],
        "median_block_delta_fps": round(statistics.median(blocks), 3),
        # None: too few blocks for a 95% distribution-free interval.
        "median_block_delta_ci": None if interval is None else {
            "low": round(interval[0], 3), "high": round(interval[1], 3),
            "confidence": round(interval[2], 4),
            "method": "order-statistic interval for the median block delta",
        },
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
    ap.add_argument("--warmup-seconds", type=float, default=0.0,
                    help="Discard whole frames through this warmup duration in every run")
    ap.add_argument("--min-duration-seconds", type=float, default=0.0,
                    help="Require this much measured time after warmup in every run")
    ap.add_argument("--max-duration-spread", type=float, default=0.05,
                    help="Maximum relative duration spread across runs (default 0.05)")
    args = ap.parse_args()
    try:
        a, b = ordered_runs(args.runs)
        run_a = load_runs(a, warmup_s=args.warmup_seconds, min_duration_s=args.min_duration_seconds)
        run_b = load_runs(b, warmup_s=args.warmup_seconds, min_duration_s=args.min_duration_seconds)
        validate_durations(run_a + run_b, args.max_duration_spread)
        result = compare_abba([fps for fps, _ in run_a], [fps for fps, _ in run_b], args.min_pairs)
        result["warmup_seconds"] = args.warmup_seconds
        result["min_duration_seconds"] = args.min_duration_seconds
        result["max_duration_spread"] = args.max_duration_spread
        result["measured_duration_seconds"] = {"A": [d for _, d in run_a], "B": [d for _, d in run_b]}
    except (ValueError, OSError, OverflowError) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
