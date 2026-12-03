#!/usr/bin/env python3
"""Samples GPU/host resource retention telemetry from Strata logs or CSVs (Item 7.13)."""

import argparse
import csv
import json
from pathlib import Path


def summarize_retention(csv_path: Path) -> dict:
    vram: list[float] = []
    ram: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if "vram_mb" in row and row["vram_mb"]:
                vram.append(float(row["vram_mb"]))
            if "ram_mb" in row and row["ram_mb"]:
                ram.append(float(row["ram_mb"]))
    return {
        "samples": max(len(vram), len(ram)),
        "vram_start_mb": vram[0] if vram else 0.0,
        "vram_end_mb": vram[-1] if vram else 0.0,
        "vram_peak_mb": max(vram, default=0.0),
        "ram_start_mb": ram[0] if ram else 0.0,
        "ram_end_mb": ram[-1] if ram else 0.0,
        "ram_peak_mb": max(ram, default=0.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize resource retention from monitor CSV")
    ap.add_argument("csv", type=Path)
    args = ap.parse_args()
    print(json.dumps(summarize_retention(args.csv), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
