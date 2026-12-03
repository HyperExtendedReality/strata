#!/usr/bin/env python3
"""Publishes a SHA-256 certified BM-v1 reference benchmark JSON (#53)."""

import argparse
import hashlib
import json
from pathlib import Path


def build_certified_report(gpu: str, avg_fps: float, one_pct_low_fps: float, frame_count: int) -> dict:
    payload = {
        "schema": "BM-v1",
        "gpu": gpu,
        "avg_fps": round(avg_fps, 3),
        "one_pct_low_fps": round(one_pct_low_fps, 3),
        "frame_count": int(frame_count),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["sha256"] = hashlib.sha256(raw).hexdigest()
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Create a SHA-256 certified BM-v1 report")
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--avg-fps", type=float, required=True)
    ap.add_argument("--one-pct-low", type=float, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    report = build_certified_report(args.gpu, args.avg_fps, args.one_pct_low, args.frames)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} sha256={report['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
