#!/usr/bin/env python3
"""Summarizes Strata monitor CSV sessions and supports --monitor-demo (#53)."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def summarize_csv(csv_path: Path) -> dict:
    frame_ms: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_number, row in enumerate(reader, start=2):
            ms = float(row["frame_ms"])
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"invalid frame_ms at CSV row {row_number}: {ms}")
            frame_ms.append(ms)
    if not frame_ms:
        raise ValueError("no valid frame_ms rows in CSV")
    avg_ms = sum(frame_ms) / len(frame_ms)
    sorted_desc = sorted(frame_ms, reverse=True)
    n_10pct = max(1, (len(sorted_desc) + 9) // 10)
    n_1pct = max(1, (len(sorted_desc) + 99) // 100)
    n_01pct = max(1, (len(sorted_desc) + 999) // 1000)
    ten_pct_ms = sum(sorted_desc[:n_10pct]) / n_10pct
    one_pct_ms = sum(sorted_desc[:n_1pct]) / n_1pct
    zero_one_pct_ms = sum(sorted_desc[:n_01pct]) / n_01pct
    return {
        "frame_count": len(frame_ms),
        "duration_s": sum(frame_ms) / 1000.0,
        "avg_fps": round(1000.0 / avg_ms, 3),
        "ten_pct_low_fps": round(1000.0 / ten_pct_ms, 3),
        "one_pct_low_fps": round(1000.0 / one_pct_ms, 3),
        "zero_one_pct_low_fps": round(1000.0 / zero_one_pct_ms, 3),
        "stutter_gt_33ms": sum(1 for ms in frame_ms if ms > 33.333),
        "stutter_gt_50ms": sum(1 for ms in frame_ms if ms > 50.0),
        "stutter_gt_150ms": sum(1 for ms in frame_ms if ms > 150.0),
    }


def compare_sessions(csv_a: Path, csv_b: Path) -> dict:
    """Compare two session CSVs (A vs B) and return deltas (Item 7.11)."""
    a = summarize_csv(csv_a)
    b = summarize_csv(csv_b)
    return {
        "run_a": a,
        "run_b": b,
        "delta_avg_fps": round(b["avg_fps"] - a["avg_fps"], 3),
        "delta_one_pct_low_fps": round(b["one_pct_low_fps"] - a["one_pct_low_fps"], 3),
        "delta_zero_one_pct_low_fps": round(
            b["zero_one_pct_low_fps"] - a["zero_one_pct_low_fps"], 3
        ),
        "delta_stutter_gt_50ms": b["stutter_gt_50ms"] - a["stutter_gt_50ms"],
    }


def write_demo_csv(out_path: Path, frames: int = 120) -> None:
    header = "frame,frame_ms,native_fps,displayed_fps,one_pct_low_fps,vram_mb,shared_mb,ram_mb,cpu_pct,gpu_ms,cpu_ms,skip_untrans,skip_mem,skip_compiling,skip_rt\n"
    lines = [header]
    for i in range(1, frames + 1):
        ms = 16.67 if i % 40 != 0 else 25.0
        fps = 1000.0 / ms
        lines.append(f"{i},{ms:.2f},{fps:.2f},{fps:.2f},40.00,4096,128,8192,35.0,12.00,6.00,0,0,0,0\n")
    out_path.write_text("".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Strata monitor CSV or generate --monitor-demo")
    ap.add_argument("--csv", type=Path, help="Input monitor CSV file")
    ap.add_argument("--gpu", default="Unknown GPU")
    ap.add_argument(
        "--bench-length",
        choices=["Short", "Medium", "Long", "Marathon"],
        default=None,
        help="Benchmark length tier to record in the BM-v1 report",
    )
    ap.add_argument(
        "--raw-log",
        type=Path,
        default=None,
        help="Optional wrapped Windows log file whose raw-byte SHA-256 is recorded as raw_log_sha256",
    )
    ap.add_argument("--out-json", type=Path, help="Write certified BM-v1 JSON report")
    ap.add_argument("--monitor-demo", type=Path, help="Generate a synthetic monitor CSV demo file")
    ap.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("CSV_A", "CSV_B"),
        help="Compare two session CSV files (A vs B) and emit deltas",
    )
    args = ap.parse_args()

    if args.monitor_demo:
        write_demo_csv(args.monitor_demo)
        print(f"wrote demo CSV to {args.monitor_demo}")
        return 0

    if args.compare:
        diff = compare_sessions(args.compare[0], args.compare[1])
        if args.out_json:
            args.out_json.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(diff, indent=2))
        return 0

    if not args.csv:
        ap.error("provide --csv, --compare, or --monitor-demo")

    stats = summarize_csv(args.csv)
    report: dict = {
        "schema": "BM-v1",
        "gpu": args.gpu,
        **stats,
    }
    if args.bench_length:
        report["bench_length"] = args.bench_length
    if args.raw_log:
        report["raw_log_sha256"] = hashlib.sha256(args.raw_log.read_bytes()).hexdigest()
    raw = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["sha256"] = hashlib.sha256(raw).hexdigest()
    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
