#!/usr/bin/env python3
"""PS5 FTP Live Save Grabber for Strata.

Connects to a PS5 FTP server on the local network, locates decrypted/mounted
ASAV save payloads under /mnt/sandbox or a user-specified remote directory,
downloads them locally, and optionally strips PS5 wrapper headers to Xbox ASAV.
"""

from __future__ import annotations

import argparse
import ftplib
import pathlib
import sys


def strip_ps5_asav_prefix(data: bytes) -> bytes:
    idx = data.find(b"ASAV")
    if idx < 0:
        raise ValueError("File does not contain an ASAV save header")
    return data[idx:]


def grab_saves(
    host: str,
    port: int,
    remote_dir: str,
    out_dir: pathlib.Path,
    convert_asav: bool,
    timeout: float,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    with ftplib.FTP() as ftp:
        ftp.connect(host, port, timeout=timeout)
        ftp.login()
        ftp.cwd(remote_dir)
        entries = ftp.nlst()
        for name in entries:
            if name in (".", ".."):
                continue
            buf = bytearray()
            try:
                ftp.retrbinary(f"RETR {name}", buf.extend)
            except ftplib.error_perm:
                continue
            payload = bytes(buf)
            if convert_asav and b"ASAV" in payload:
                payload = strip_ps5_asav_prefix(payload)
            dest = out_dir / pathlib.Path(name).name
            dest.write_bytes(payload)
            downloaded += 1
            print(f"[OK] Downloaded {name} -> {dest} ({len(payload)} bytes)")
    return downloaded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="PS5 LAN IP address")
    parser.add_argument("--port", type=int, default=2121, help="PS5 FTP port (default: 2121)")
    parser.add_argument(
        "--remote-dir",
        default="/data/saves",
        help="Remote FTP directory containing save files",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("ps5_saves_import"),
        help="Local output directory",
    )
    parser.add_argument(
        "--convert-asav",
        action="store_true",
        help="Strip PS5 wrapper bytes before the ASAV header",
    )
    parser.add_argument("--timeout", type=float, default=10.0, help="Socket timeout in seconds")
    args = parser.parse_args()

    try:
        count = grab_saves(
            host=args.host,
            port=args.port,
            remote_dir=args.remote_dir,
            out_dir=args.out,
            convert_asav=args.convert_asav,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(f"[FAIL] PS5 FTP grab failed: {exc}", file=sys.stderr)
        return 1

    print(f"[OK] Grabbed {count} save file(s) into {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
