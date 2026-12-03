#!/usr/bin/env python3
"""Gate memory-stop watchdog & memory.csv growth-slope telemetry (Item 7.6).

Monitors a target PID's private/commit memory, writes memory.csv, computes the
linear-regression growth slope (MiB/min), and terminates the process before
exhausting host RAM.
"""

import argparse
import csv
import json
import os
import signal
import sys
import time
from pathlib import Path


def compute_growth_slope_mib_per_min(samples: list[tuple[float, float]]) -> float:
    """Computes ordinary least-squares slope in MiB/min from (elapsed_s, mib) pairs."""
    if len(samples) < 2:
        return 0.0
    xs = [t / 60.0 for t, _ in samples]
    ys = [m for _, m in samples]
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 1e-12:
        return 0.0
    numer = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return round(numer / denom, 3)


def analyze_memory_csv(csv_path: Path) -> dict:
    samples: list[tuple[float, float]] = []
    peak_mib = 0.0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            t = float(row["elapsed_s"])
            mib = float(row["private_mib"])
            samples.append((t, mib))
            if mib > peak_mib:
                peak_mib = mib
    return {
        "samples": len(samples),
        "peak_private_mib": round(peak_mib, 2),
        "growth_slope_mib_per_min": compute_growth_slope_mib_per_min(samples),
    }


def _read_pid_private_mib(pid: int) -> float | None:
    if sys.platform.startswith("linux"):
        status = Path(f"/proc/{pid}/status")
        if not status.exists():
            return None
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return kb / 1024.0
        return None
    return None


def watch_pid(pid: int, csv_out: Path, max_gb: float, interval_s: float) -> dict:
    max_mib = max_gb * 1024.0
    start = time.monotonic()
    samples: list[tuple[float, float]] = []
    terminated = False
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["elapsed_s", "private_mib"])
        while True:
            mib = _read_pid_private_mib(pid)
            if mib is None:
                break
            elapsed = round(time.monotonic() - start, 2)
            samples.append((elapsed, mib))
            writer.writerow([elapsed, round(mib, 2)])
            f.flush()
            if mib >= max_mib:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
                terminated = True
                break
            time.sleep(interval_s)
    return {
        "pid": pid,
        "terminated_by_watchdog": terminated,
        "samples": len(samples),
        "peak_private_mib": round(max((m for _, m in samples), default=0.0), 2),
        "growth_slope_mib_per_min": compute_growth_slope_mib_per_min(samples),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate memory-stop watchdog & memory.csv analyzer")
    ap.add_argument("--analyze", type=Path, help="Analyze an existing memory.csv")
    ap.add_argument("--pid", type=int, help="Target PID to watch")
    ap.add_argument("--csv", type=Path, default=Path("memory.csv"), help="Output memory.csv path")
    ap.add_argument("--max-gb", type=float, default=24.0, help="Terminate PID if private RAM >= GiB")
    ap.add_argument("--interval", type=float, default=2.0, help="Poll interval in seconds")
    args = ap.parse_args()
    if args.analyze:
        print(json.dumps(analyze_memory_csv(args.analyze), indent=2))
        return 0
    if args.pid:
        print(json.dumps(watch_pid(args.pid, args.csv, args.max_gb, args.interval), indent=2))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
