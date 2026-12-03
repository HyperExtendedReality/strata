#!/usr/bin/env python3
"""Certified BM-v1 benchmark report verifier for Strata (#53, 7.6).

Supports:
- Certified BM-v1 JSON report schema + canonical SHA-256 verification.
- `-BenchLength` / `--bench-length` duration tiers (`Short`, `Medium`, `Long`, `Marathon`).
- Raw file SHA-256 fingerprint preservation for wrapped Windows benchmark logs
  (UTF-8 BOM / CRLF preserved verbatim).
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REQUIRED_KEYS = (
    "schema",
    "gpu",
    "avg_fps",
    "one_pct_low_fps",
    "frame_count",
    "sha256",
)

BENCH_LENGTH_TIERS: dict[str, dict[str, int]] = {
    "Short": {"min_frames": 120, "min_duration_s": 15},
    "Medium": {"min_frames": 1800, "min_duration_s": 60},
    "Long": {"min_frames": 5400, "min_duration_s": 180},
    "Marathon": {"min_frames": 18000, "min_duration_s": 600},
}


def canonical_payload(data: dict) -> bytes:
    filtered = {k: v for k, v in data.items() if k != "sha256"}
    return json.dumps(filtered, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_digest(data: dict) -> str:
    return hashlib.sha256(canonical_payload(data)).hexdigest()


def raw_file_sha256(path: Path) -> str:
    """Compute SHA-256 over the exact raw bytes of a file (preserving BOM/CRLF)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_wrapped_json(raw_bytes: bytes) -> dict:
    """Parse either a plain JSON report or a Windows log wrapping a BM-v1 JSON block."""
    text = raw_bytes.decode("utf-8-sig")
    stripped = text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    # Wrapped Windows log: look for a JSON object containing "BM-v1".
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("no JSON benchmark payload found in input")


def verify_report(
    data: dict,
    *,
    bench_length: str | None = None,
    raw_log_path: Path | None = None,
    raw_bytes: bytes | None = None,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["report must be a JSON object"]

    def positive_finite(value: object) -> bool:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        try:
            return math.isfinite(value) and value > 0
        except OverflowError:
            return False

    for key in REQUIRED_KEYS:
        if key not in data:
            errors.append(f"missing required field: {key}")
    if data.get("schema") != "BM-v1":
        errors.append(f"unexpected schema: {data.get('schema')!r} (expected 'BM-v1')")
    if type(data.get("frame_count")) is not int or data["frame_count"] <= 0:
        errors.append("frame_count must be a positive integer")
    if not isinstance(data.get("gpu"), str) or not data["gpu"].strip():
        errors.append("gpu must be a nonempty string")
    for metric in ("avg_fps", "one_pct_low_fps"):
        if not positive_finite(data.get(metric)):
            errors.append(f"{metric} must be a positive finite number")
    if (positive_finite(data.get("avg_fps")) and positive_finite(data.get("one_pct_low_fps"))
            and data["one_pct_low_fps"] > data["avg_fps"]):
        errors.append("one_pct_low_fps must not exceed avg_fps")
    if "duration_s" in data and not positive_finite(data["duration_s"]):
        errors.append("duration_s must be a positive finite number")
    if "sha256" in data:
        expected = compute_digest(data)
        if data["sha256"] != expected:
            errors.append(f"sha256 mismatch: got {data['sha256']}, expected {expected}")

    tier_name = bench_length or data.get("bench_length")
    if tier_name is not None:
        if not isinstance(tier_name, str) or tier_name not in BENCH_LENGTH_TIERS:
            errors.append(
                f"unknown bench_length tier: {tier_name!r} "
                f"(expected one of {', '.join(BENCH_LENGTH_TIERS)})"
            )
        else:
            tier = BENCH_LENGTH_TIERS[tier_name]
            fc = data.get("frame_count", 0)
            if type(fc) is int and fc < tier["min_frames"]:
                errors.append(
                    f"frame_count {fc} below {tier_name} tier minimum ({tier['min_frames']})"
                )
            duration_s = data.get("duration_s")
            if duration_s is None:
                errors.append(f"duration_s required for {tier_name} tier")
            elif positive_finite(duration_s) and duration_s < tier["min_duration_s"]:
                errors.append(
                    f"duration_s {duration_s} below {tier_name} tier minimum ({tier['min_duration_s']}s)"
                )

    expected_raw_hash = data.get("raw_log_sha256")
    if expected_raw_hash is not None:
        if raw_log_path is not None:
            actual_raw = raw_file_sha256(raw_log_path)
            if actual_raw != expected_raw_hash:
                errors.append(
                    f"raw_log_sha256 mismatch: got {expected_raw_hash}, actual {actual_raw}"
                )
        elif raw_bytes is not None:
            actual_raw = hashlib.sha256(raw_bytes).hexdigest()
            if actual_raw != expected_raw_hash:
                errors.append(
                    f"raw_log_sha256 mismatch: got {expected_raw_hash}, actual {actual_raw}"
                )

    return errors


def _normalize_argv(argv: list[str]) -> list[str]:
    """Allow PowerShell-style `-BenchLength Medium` alongside `--bench-length Medium`."""
    out: list[str] = []
    for tok in argv:
        if tok == "-BenchLength":
            out.append("--bench-length")
        elif tok == "-RawLog":
            out.append("--raw-log")
        else:
            out.append(tok)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Verify certified BM-v1 benchmark reports")
    ap.add_argument(
        "--bench-length",
        choices=list(BENCH_LENGTH_TIERS.keys()),
        default=None,
        help="Enforce minimum frame count / duration for the given benchmark length tier",
    )
    ap.add_argument(
        "--raw-log",
        type=Path,
        default=None,
        help="Optional wrapped Windows log file to verify raw_log_sha256 against",
    )
    ap.add_argument("reports", nargs="+", help="BM-v1 JSON report(s) or wrapped Windows log(s)")
    args = ap.parse_args(_normalize_argv(argv[1:]))

    failed = 0
    for arg in args.reports:
        path = Path(arg)
        raw_bytes = path.read_bytes()
        data = extract_wrapped_json(raw_bytes)
        errs = verify_report(
            data,
            bench_length=args.bench_length,
            raw_log_path=args.raw_log,
            raw_bytes=raw_bytes if args.raw_log is None else None,
        )
        if errs:
            failed += 1
            print(f"FAIL {path}: {'; '.join(errs)}", file=sys.stderr)
        else:
            tier_tag = f" tier={args.bench_length or data.get('bench_length', 'default')}"
            fp = hashlib.sha256(raw_bytes).hexdigest()[:12]
            print(
                f"OK   {path} ({data['gpu']} avg={data['avg_fps']:.2f} "
                f"1%={data['one_pct_low_fps']:.2f}{tier_tag} raw={fp})"
            )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
