#!/usr/bin/env python3
"""Take-to-Fault Log Analyzer with QPC-Ordered Intervals (Item 7.10).

Parses take/fault diagnostic log lines, sorts events by QPC (QueryPerformanceCounter)
timestamp, pairs each `take` event with the next matching `fault` event for the same
address (or global stream when address is omitted), and reports QPC-ordered intervals.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s,]+)")


@dataclass(frozen=True)
class FaultEvent:
    qpc: int
    kind: str  # "take" or "fault"
    addr: str
    detail: str = ""


@dataclass(frozen=True)
class TakeToFaultInterval:
    addr: str
    take_qpc: int
    fault_qpc: int
    delta_qpc: int
    delta_ms: float


def parse_log_lines(lines: Iterable[str]) -> list[FaultEvent]:
    """Parse log lines containing `qpc=<int> kind=take|fault [addr=<hex>]`."""
    events: list[FaultEvent] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        kv = dict(KV_RE.findall(line))
        if "qpc" not in kv or "kind" not in kv:
            continue
        kind = kv["kind"].lower()
        if kind not in ("take", "fault"):
            continue
        try:
            qpc = int(kv["qpc"], 0)
        except ValueError:
            continue
        addr = kv.get("addr", "global").lower()
        detail = kv.get("detail", "")
        events.append(FaultEvent(qpc=qpc, kind=kind, addr=addr, detail=detail))
    events.sort(key=lambda e: (e.qpc, 0 if e.kind == "take" else 1))
    return events


def compute_intervals(
    events: Iterable[FaultEvent],
    qpc_freq_hz: int = 10_000_000,
) -> list[TakeToFaultInterval]:
    """Pair QPC-ordered `take` events with subsequent `fault` events per address."""
    ordered = sorted(events, key=lambda e: (e.qpc, 0 if e.kind == "take" else 1))
    pending_takes: dict[str, int] = {}
    intervals: list[TakeToFaultInterval] = []
    freq = max(1, int(qpc_freq_hz))
    for ev in ordered:
        if ev.kind == "take":
            pending_takes[ev.addr] = ev.qpc
        elif ev.kind == "fault":
            take_qpc = pending_takes.pop(ev.addr, None)
            if take_qpc is not None and ev.qpc >= take_qpc:
                delta_qpc = ev.qpc - take_qpc
                delta_ms = (delta_qpc * 1000.0) / freq
                intervals.append(
                    TakeToFaultInterval(
                        addr=ev.addr,
                        take_qpc=take_qpc,
                        fault_qpc=ev.qpc,
                        delta_qpc=delta_qpc,
                        delta_ms=round(delta_ms, 4),
                    )
                )
    return intervals


def summarize_intervals(intervals: list[TakeToFaultInterval]) -> dict:
    if not intervals:
        return {
            "count": 0,
            "min_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
            "intervals": [],
        }
    ms_vals = sorted(i.delta_ms for i in intervals)
    p95_idx = min(len(ms_vals) - 1, int(0.95 * (len(ms_vals) - 1)))
    return {
        "count": len(intervals),
        "min_ms": round(ms_vals[0], 4),
        "median_ms": round(statistics.median(ms_vals), 4),
        "p95_ms": round(ms_vals[p95_idx], 4),
        "max_ms": round(ms_vals[-1], 4),
        "intervals": [
            {
                "addr": i.addr,
                "take_qpc": i.take_qpc,
                "fault_qpc": i.fault_qpc,
                "delta_qpc": i.delta_qpc,
                "delta_ms": i.delta_ms,
            }
            for i in intervals
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze take-to-fault intervals in QPC order")
    ap.add_argument("log_file", type=Path, help="Input log file containing qpc/kind/addr entries")
    ap.add_argument("--qpc-freq", type=int, default=10_000_000, help="QPC frequency in Hz (default 10 MHz)")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary")
    args = ap.parse_args()

    lines = args.log_file.read_text(encoding="utf-8").splitlines()
    events = parse_log_lines(lines)
    intervals = compute_intervals(events, qpc_freq_hz=args.qpc_freq)
    summary = summarize_intervals(intervals)
    if args.as_json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"faultbook: count={summary['count']} min={summary['min_ms']:.3f}ms "
            f"median={summary['median_ms']:.3f}ms p95={summary['p95_ms']:.3f}ms max={summary['max_ms']:.3f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
