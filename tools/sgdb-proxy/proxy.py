#!/usr/bin/env python3
"""Lightweight local SteamGridDB artwork proxy (`sgdb-proxy`, 7.7).

Caches game cover artwork locally so the Strata launcher can display library
art without embedding an API key in the frontend bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

SGDB_API_BASE = "https://www.steamgriddb.com/api/v2"


class SgdbProxyHandler(http.server.BaseHTTPRequestHandler):
    cache_dir: Path = Path(".sgdb-cache")
    api_key: str = ""

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, {"status": "ok", "has_api_key": bool(self.api_key)})
            return
        if parsed.path != "/cover":
            self._send_json(404, {"error": "not found"})
            return

        qs = urllib.parse.parse_qs(parsed.query)
        title = (qs.get("title") or [""])[0].strip()
        if not title:
            self._send_json(400, {"error": "missing title query parameter"})
            return

        key_hash = hashlib.sha256(title.lower().encode("utf-8")).hexdigest()[:16]
        cache_file = self.cache_dir / f"{key_hash}.json"
        if cache_file.exists():
            self._send_json(200, json.loads(cache_file.read_text(encoding="utf-8")))
            return

        if not self.api_key:
            self._send_json(200, {"title": title, "cover_url": None, "cached": False})
            return

        req = urllib.request.Request(
            f"{SGDB_API_BASE}/search/autocomplete/{urllib.parse.quote(title)}",
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                search_data = json.loads(resp.read().decode("utf-8"))
            games = search_data.get("data") or []
            cover_url = None
            if games:
                game_id = games[0]["id"]
                grid_req = urllib.request.Request(
                    f"{SGDB_API_BASE}/grids/game/{game_id}",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                with urllib.request.urlopen(grid_req, timeout=10) as gresp:
                    grids = json.loads(gresp.read().decode("utf-8")).get("data") or []
                if grids:
                    cover_url = grids[0].get("url")
            result = {"title": title, "cover_url": cover_url, "cached": True}
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(result), encoding="utf-8")
            self._send_json(200, result)
        except Exception as exc:  # noqa: BLE001
            self._send_json(502, {"error": str(exc)})


def main() -> int:
    ap = argparse.ArgumentParser(description="Local SteamGridDB artwork proxy for Strata Launcher")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--cache-dir", type=Path, default=Path(".sgdb-cache"))
    args = ap.parse_args()

    SgdbProxyHandler.cache_dir = args.cache_dir
    SgdbProxyHandler.api_key = os.environ.get("SGDB_API_KEY", "")
    server = http.server.ThreadingHTTPServer((args.host, args.port), SgdbProxyHandler)
    print(f"sgdb-proxy listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
