#!/usr/bin/env python3
"""Samples Linux cgroup v2 memory.current and cpu.stat for isolated runs (Item 7.13)."""

import argparse
import json
import time
from pathlib import Path


def sample_cgroup(cgroup_dir: Path) -> dict:
    mem_cur = cgroup_dir / "memory.current"
    mem_peak = cgroup_dir / "memory.peak"
    return {
        "timestamp_s": round(time.time(), 2),
        "memory_current_bytes": int(mem_cur.read_text().strip()) if mem_cur.exists() else 0,
        "memory_peak_bytes": int(mem_peak.read_text().strip()) if mem_peak.exists() else 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Sample Linux cgroup v2 memory stats")
    ap.add_argument("--cgroup", type=Path, default=Path("/sys/fs/cgroup"))
    args = ap.parse_args()
    print(json.dumps(sample_cgroup(args.cgroup), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
