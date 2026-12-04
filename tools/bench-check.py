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
import re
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

# BM-v1 is a closed schema: an unknown field is more likely a typo (for
# example ``duration`` for ``duration_s``) that would skip a check than data.
KNOWN_KEYS = frozenset(REQUIRED_KEYS) | {
    "duration_s",
    "ten_pct_low_fps",
    "zero_one_pct_low_fps",
    "stutter_gt_33ms",
    "stutter_gt_50ms",
    "stutter_gt_150ms",
    "bench_length",
    "raw_log_sha256",
}

# Reports and wrapped logs larger than this are rejected before parsing.
MAX_INPUT_BYTES = 16 * 1024 * 1024

# Stutter thresholds in seconds, used to bound counts by the measured duration.
STUTTER_THRESHOLDS_S = {
    "stutter_gt_33ms": 0.033333,
    "stutter_gt_50ms": 0.050,
    "stutter_gt_150ms": 0.150,
}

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
    """Hash exact raw bytes, enforcing the same input limit as report parsing."""
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        while chunk := stream.read(min(1024 * 1024, MAX_INPUT_BYTES + 1 - total)):
            total += len(chunk)
            if total > MAX_INPUT_BYTES:
                raise ValueError(f"raw log exceeds {MAX_INPUT_BYTES} bytes")
            digest.update(chunk)
    return digest.hexdigest()


def extract_wrapped_json(raw_bytes: bytes) -> dict:
    """Parse either a plain JSON report or a Windows log wrapping a BM-v1 JSON block."""
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("JSON numbers must be finite")
        return number

    def invalid_constant(value):
        raise ValueError(f"invalid JSON numeric constant: {value}")

    def parse(payload):
        return json.loads(payload, object_pairs_hook=unique_object,
                          parse_float=finite_float, parse_constant=invalid_constant)

    text = raw_bytes.decode("utf-8-sig")
    stripped = text.strip()
    if stripped.startswith("{"):
        return parse(stripped)
    # Wrapped Windows log: look for a JSON object containing "BM-v1".
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return parse(text[start : end + 1])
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
    for key in sorted(set(data) - KNOWN_KEYS):
        errors.append(f"unknown field: {key!r}")
    if "sha256" in data and (not isinstance(data["sha256"], str)
                             or not re.fullmatch(r"[0-9a-f]{64}", data["sha256"])):
        errors.append("sha256 must be a lowercase SHA-256 hex digest")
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
    # Older BM-v1 reports may omit these fields, but any metrics present must
    # describe a possible set of observations, not just have a valid digest.
    for metric in ("ten_pct_low_fps", "zero_one_pct_low_fps"):
        if metric in data and not positive_finite(data[metric]):
            errors.append(f"{metric} must be a positive finite number")
    ordered_fps = ("avg_fps", "ten_pct_low_fps", "one_pct_low_fps", "zero_one_pct_low_fps")
    present_fps = [(name, data[name]) for name in ordered_fps
                   if name in data and positive_finite(data[name])]
    for (higher_name, higher), (lower_name, lower) in zip(present_fps, present_fps[1:]):
        if lower > higher:
            errors.append(f"{lower_name} must not exceed {higher_name}")
    stutters = ("stutter_gt_33ms", "stutter_gt_50ms", "stutter_gt_150ms")
    present_stutters = []
    for metric in stutters:
        if metric not in data:
            continue
        count = data[metric]
        if type(count) is not int or count < 0:
            errors.append(f"{metric} must be a nonnegative integer")
        elif type(data.get("frame_count")) is int and count > data["frame_count"]:
            errors.append(f"{metric} must not exceed frame_count")
        else:
            present_stutters.append((metric, count))
    for (lower_name, lower), (higher_name, higher) in zip(present_stutters, present_stutters[1:]):
        if higher > lower:
            errors.append(f"{higher_name} must not exceed {lower_name}")
    if "duration_s" in data and not positive_finite(data["duration_s"]):
        errors.append("duration_s must be a positive finite number")
    elif "duration_s" in data:
        # Every counted stutter frame lasted longer than its threshold, so the
        # stutters alone cannot add up to more than the whole run.
        for metric, count in present_stutters:
            if count * STUTTER_THRESHOLDS_S[metric] > data["duration_s"]:
                errors.append(f"{metric} is inconsistent with duration_s")
    # fps-session computes duration from the same frame times used for avg_fps,
    # then rounds FPS to three decimal places. Allow that rounding plus a small
    # floating-point margin, but reject reports whose fields describe different runs.
    duration = data.get("duration_s")
    avg = data.get("avg_fps")
    frames = data.get("frame_count")
    if positive_finite(duration) and positive_finite(avg) and type(frames) is int and frames > 0:
        try:
            measured_fps = frames / duration
            if not math.isfinite(measured_fps) or abs(measured_fps - avg) > 0.00051:
                errors.append("avg_fps is inconsistent with frame_count and duration_s")
        except OverflowError:
            errors.append("frame_count and duration_s are outside the supported numeric range")
    if "sha256" in data:
        expected = compute_digest(data)
        if data["sha256"] != expected:
            errors.append(f"sha256 mismatch: got {data['sha256']}, expected {expected}")

    declared_tier = data.get("bench_length")
    if bench_length is not None and declared_tier is not None and declared_tier != bench_length:
        errors.append(
            f"bench_length {declared_tier!r} does not match required tier {bench_length!r}"
        )
    tier_name = bench_length if bench_length is not None else declared_tier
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
        if not isinstance(expected_raw_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_raw_hash):
            errors.append("raw_log_sha256 must be a lowercase SHA-256 hex digest")
        elif raw_log_path is not None:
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
        else:
            errors.append("raw_log_sha256 cannot be verified without the raw log")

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
        try:
            with path.open("rb") as stream:
                raw_bytes = stream.read(MAX_INPUT_BYTES + 1)
            if len(raw_bytes) > MAX_INPUT_BYTES:
                raise ValueError(f"input exceeds {MAX_INPUT_BYTES} bytes")
            data = extract_wrapped_json(raw_bytes)
            errs = verify_report(
                data,
                bench_length=args.bench_length,
                raw_log_path=args.raw_log,
                raw_bytes=raw_bytes if args.raw_log is None else None,
            )
        except (OSError, UnicodeError, ValueError, OverflowError) as exc:
            failed += 1
            print(f"FAIL {path}: {exc}", file=sys.stderr)
            continue
        if errs:
            failed += 1
            print(f"FAIL {path}: {'; '.join(errs)}", file=sys.stderr)
        else:
            tier_tag = f" tier={args.bench_length or data.get('bench_length', 'default')}"
            fp = hashlib.sha256(raw_bytes).hexdigest()[:12]
            print(
                f"OK   {path} ({data['gpu']} avg={data['avg_fps']:.2f} "
                f"1%={data['one_pct_low_fps']:.2f}{tier_tag} raw={fp}; "
                "digest checks integrity, not provenance)"
            )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
