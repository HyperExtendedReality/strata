#!/usr/bin/env python3
"""AWC audio bank parser, manifest generator, and Opus/XMA/cue/marker validator.

Usage:
    python tools/awc_manifest.py <bank.awc | dir of .awc> [--out FILE] [--format csv|json] [--markers]

Parses RAGE AWC (ADAT / TADA) audio banks without decoding audio, emitting CSV or JSON
manifests with stream IDs, codecs, channels, sample rates, declared sample counts,
decoded durations, streamed-music metadata, cue/marker tables, and consistency warnings.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

FIELDS = (
    "bank",
    "stream",
    "codec",
    "codec_name",
    "channels",
    "sample_rate",
    "declared_samples",
    "duration_s",
    "streamed_music",
    "data_offset",
    "data_size",
    "bank_size",
    "marker_count",
    "notes",
)

CODEC_NAMES = {
    0x00: "PCM16",
    0x02: "PCM float32",
    0x05: "XMA2",
    0x0B: "Opus",
}

TAG_DATA = 0x55
TAG_FORMAT = 0xFA
TAG_MARKERS = 0xBD
TAG_STREAM_FORMAT = 0x48


def parse_awc(data: bytes) -> dict[str, Any]:
    """Parse an AWC container (little-endian ADAT or big-endian TADA)."""
    if len(data) < 16:
        raise ValueError("file too small to be an AWC bank")

    magic = data[:4]
    if magic == b"ADAT":
        endian = "<"
    elif magic == b"TADA":
        endian = ">"
    else:
        raise ValueError(f"unsupported AWC magic {magic!r}")

    version_flags, stream_count, header_size = struct.unpack_from(f"{endian}III", data, 4)
    version = version_flags & 0xFFFF
    flags = (version_flags >> 16) & 0xFFFF

    offset = 16
    if flags & 0x01:
        # Optional stream-info offset table
        offset += 2 * stream_count

    streams: list[dict[str, Any]] = []
    if offset + stream_count * 4 > len(data):
        raise ValueError("truncated AWC stream header table")

    stream_headers = []
    for _ in range(stream_count):
        word = struct.unpack_from(f"{endian}I", data, offset)[0]
        offset += 4
        tag_count = (word >> 29) & 0x7
        stream_id = word & 0x1FFFFFFF
        stream_headers.append((stream_id, tag_count))

    for stream_id, tag_count in stream_headers:
        tags: list[tuple[int, int, int]] = []
        for _ in range(tag_count):
            if offset + 8 > len(data):
                raise ValueError("truncated AWC chunk tag")
            raw = struct.unpack_from(f"{endian}Q", data, offset)[0]
            offset += 8
            tag_type = (raw >> 56) & 0xFF
            tag_size = (raw >> 28) & 0x0FFFFFFF
            tag_offset = raw & 0x0FFFFFFF
            tags.append((tag_type, tag_offset, tag_size))

        codec = 0
        channels = 1
        sample_rate = 0
        declared_samples = 0
        data_offset = 0
        data_size = 0
        streamed_music = False
        markers: list[dict[str, Any]] = []

        for tag_type, tag_offset, tag_size in tags:
            if tag_type == TAG_DATA:
                data_offset, data_size = tag_offset, tag_size
            elif tag_type == TAG_FORMAT and tag_offset + 12 <= len(data):
                declared_samples = struct.unpack_from(f"{endian}I", data, tag_offset)[0]
                sample_rate = struct.unpack_from(f"{endian}H", data, tag_offset + 8)[0]
                codec = data[tag_offset + 11] if tag_offset + 12 <= len(data) else 0
                if tag_size >= 16 and tag_offset + 16 <= len(data):
                    channels = max(1, data[tag_offset + 12] or 1)
            elif tag_type == TAG_STREAM_FORMAT and tag_offset + 12 <= len(data):
                streamed_music = True
                declared_samples = struct.unpack_from(f"{endian}I", data, tag_offset)[0]
                sample_rate = struct.unpack_from(f"{endian}H", data, tag_offset + 4)[0]
                channels = max(1, data[tag_offset + 6] or 1)
                codec = data[tag_offset + 7]
            elif tag_type == TAG_MARKERS and tag_offset + 4 <= len(data):
                count = min(tag_size // 16, 4096)
                for idx in range(count):
                    m_off = tag_offset + idx * 16
                    if m_off + 16 > len(data):
                        break
                    name_hash, value, sample_off, _pad = struct.unpack_from(
                        f"{endian}IIII", data, m_off
                    )
                    markers.append(
                        {
                            "name_hash": f"0x{name_hash:08X}",
                            "value": value,
                            "sample_offset": sample_off,
                        }
                    )

        streams.append(
            {
                "stream_id": stream_id,
                "codec": codec,
                "channels": channels,
                "sample_rate": sample_rate,
                "declared_samples": declared_samples,
                "streamed_music": streamed_music,
                "data_offset": data_offset,
                "data_size": data_size,
                "markers": markers,
            }
        )

    return {
        "version": version,
        "flags": flags,
        "header_size": header_size,
        "streams": streams,
    }


def decoded_duration_s(
    codec: int, channels: int, sample_rate: int, declared_samples: int, streamed: bool
) -> float | None:
    if codec == 0x0B and not streamed:
        return declared_samples / channels / 48000.0 if channels > 0 else None
    return declared_samples / float(sample_rate) if sample_rate > 0 else None


def consistency_notes(
    codec: int,
    channels: int,
    sample_rate: int,
    declared_samples: int,
    data_offset: int,
    data_size: int,
    bank_size: int,
    streamed: bool,
) -> str:
    notes: list[str] = []
    if sample_rate <= 0:
        notes.append("sample rate is zero")
    elif sample_rate < 1000 or sample_rate > 192000:
        notes.append(f"sample rate {sample_rate} Hz outside 1-192 kHz")
    if declared_samples == 0:
        notes.append("no samples declared")
    if data_size == 0:
        notes.append("data size is zero")
    if data_offset < 0 or data_size < 0 or data_offset + data_size > bank_size:
        notes.append("data range outside bank")
    dur = decoded_duration_s(codec, channels, sample_rate, declared_samples, streamed)
    if dur is not None:
        if declared_samples and dur < 0.001:
            notes.append(f"duration {dur:.6f}s under 1 ms")
        if dur > 24 * 3600:
            notes.append(f"duration {dur:.1f}s over 24 h")
    if codec == 0x0B and sample_rate not in (0, 48000):
        notes.append("Opus decodes at 48 kHz")
    if codec == 0x00:
        expected = declared_samples * channels * 2
        if data_size != expected:
            notes.append(f"PCM16 data {data_size}B != expected {expected}B")
    elif codec == 0x02:
        expected = declared_samples * channels * 4
        if data_size != expected:
            notes.append(f"PCM float32 data {data_size}B != expected {expected}B")
    return "; ".join(notes)


def collect_rows(target: Path, include_markers: bool = False) -> tuple[int, list[dict[str, Any]]]:
    if target.is_file():
        files = [(target, target.name)]
        single = True
    elif target.is_dir():
        files = [
            (p, str(p.relative_to(target)).replace("\\", "/"))
            for p in sorted(target.rglob("*.awc"))
        ]
        single = False
    else:
        raise FileNotFoundError(f"path not found: {target}")

    rows: list[dict[str, Any]] = []
    bank_count = 0
    for path, rel in files:
        try:
            raw = path.read_bytes()
            parsed = parse_awc(raw)
        except Exception as exc:
            print(f"warning: skipping {rel}: {exc}", file=sys.stderr)
            if single:
                raise SystemExit(2)
            continue

        bank_count += 1
        bank_size = len(raw)
        for st in parsed["streams"]:
            dur = decoded_duration_s(
                st["codec"],
                st["channels"],
                st["sample_rate"],
                st["declared_samples"],
                st["streamed_music"],
            )
            row: dict[str, Any] = {
                "bank": rel,
                "stream": f"{st['stream_id']:08X}",
                "codec": f"0x{st['codec']:02X}",
                "codec_name": CODEC_NAMES.get(st["codec"], "unknown"),
                "channels": st["channels"],
                "sample_rate": st["sample_rate"],
                "declared_samples": st["declared_samples"],
                "duration_s": None if dur is None else round(dur, 6),
                "streamed_music": st["streamed_music"],
                "data_offset": st["data_offset"],
                "data_size": st["data_size"],
                "bank_size": bank_size,
                "marker_count": len(st["markers"]),
                "notes": consistency_notes(
                    st["codec"],
                    st["channels"],
                    st["sample_rate"],
                    st["declared_samples"],
                    st["data_offset"],
                    st["data_size"],
                    bank_size,
                    st["streamed_music"],
                ),
            }
            if include_markers:
                row["markers"] = st["markers"]
            rows.append(row)
    return bank_count, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate AWC audio bank stream manifest (CSV/JSON).")
    ap.add_argument("input", help="Path to an .awc file or directory of .awc files")
    ap.add_argument("--out", help="Output file path (default: stdout)")
    ap.add_argument("--format", choices=("csv", "json"), help="Output format")
    ap.add_argument("--markers", action="store_true", help="Include marker/cue details in JSON output")
    args = ap.parse_args(argv)

    fmt = args.format
    if not fmt:
        fmt = "json" if (args.out and args.out.lower().endswith(".json")) else "csv"

    bank_count, rows = collect_rows(Path(args.input), include_markers=args.markers and fmt == "json")

    out_fh = open(args.out, "w", encoding="utf-8", newline="") if args.out else sys.stdout
    try:
        if fmt == "json":
            payload = {
                "bank_count": bank_count,
                "stream_count": len(rows),
                "streamed_music_channel_count": sum(1 for r in rows if r["streamed_music"]),
                "streams": rows,
            }
            json.dump(payload, out_fh, indent=2)
            out_fh.write("\n")
        else:
            writer = csv.DictWriter(out_fh, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    finally:
        if args.out:
            out_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
