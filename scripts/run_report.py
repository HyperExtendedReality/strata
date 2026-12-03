#!/usr/bin/env python3
"""Generate a self-contained HTML session report from a Strata run JSON report
and optional --monitor-log JSONL telemetry stream.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def render_html(report: dict, monitor_samples: list[dict]) -> str:
    title = html.escape(str(report.get("title", "unknown")))
    status = html.escape(str(report.get("status", "unknown")))
    p50 = report.get("frame_ms_p50") or 0.0
    p95 = report.get("frame_ms_p95") or 0.0
    p99 = report.get("frame_ms_p99") or 0.0
    over_50 = report.get("frames_over_50ms", 0)
    over_100 = report.get("frames_over_100ms", 0)
    present_calls = report.get("present_calls", 0)
    frames_shown = report.get("frames_shown", 0)

    sample_rows = "\n".join(
        f"<tr><td>{s.get('elapsed_s', 0.0):.1f}s</td><td>{s.get('frame', 0)}</td>"
        f"<td>{s.get('rendered_fps', 0.0):.1f}</td><td>{s.get('fg_fps', 0.0):.1f}</td>"
        f"<td>{s.get('frametime_ms', 0.0):.2f} ms</td></tr>"
        for s in monitor_samples[:500]
    )

    raw_json = html.escape(json.dumps(report, indent=2))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Strata Session Report - {title}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f1117; color: #e6edf3; margin: 2rem; }}
  h1, h2 {{ color: #79c0ff; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin: 1rem 0; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1rem; }}
  .val {{ font-size: 1.5rem; font-weight: 700; color: #56d364; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; }}
  th, td {{ border: 1px solid #30363d; padding: 0.4rem 0.6rem; text-align: left; }}
  th {{ background: #161b22; }}
  pre {{ background: #161b22; border: 1px solid #30363d; padding: 1rem; overflow-x: auto; border-radius: 8px; }}
</style>
</head>
<body>
  <h1>Strata Session Report</h1>
  <p><strong>Title:</strong> {title} &nbsp;|&nbsp; <strong>Status:</strong> {status}</p>
  <div class="grid">
    <div class="card"><div>Present / Shown</div><div class="val">{present_calls} / {frames_shown}</div></div>
    <div class="card"><div>Frame p50</div><div class="val">{p50:.2f} ms</div></div>
    <div class="card"><div>Frame p95</div><div class="val">{p95:.2f} ms</div></div>
    <div class="card"><div>Frame p99</div><div class="val">{p99:.2f} ms</div></div>
    <div class="card"><div>Frames &gt; 50ms / 100ms</div><div class="val">{over_50} / {over_100}</div></div>
  </div>
  <h2>Live Monitor Telemetry ({len(monitor_samples)} samples)</h2>
  <table>
    <thead><tr><th>Time</th><th>Frame</th><th>Rendered FPS</th><th>FG FPS</th><th>Frame Time</th></tr></thead>
    <tbody>{sample_rows}</tbody>
  </table>
  <h2>Raw Session JSON</h2>
  <pre>{raw_json}</pre>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate HTML session report from Strata run JSON")
    parser.add_argument("report_json", type=Path, help="Path to strata-cli --report JSON file")
    parser.add_argument("--monitor-log", type=Path, default=None, help="Optional --monitor-log JSONL file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output HTML file path")
    args = parser.parse_args()

    report = json.loads(args.report_json.read_text(encoding="utf-8"))
    samples: list[dict] = []
    if args.monitor_log and args.monitor_log.is_file():
        for line in args.monitor_log.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    args.output.write_text(render_html(report, samples), encoding="utf-8")
    print(f"[OK] Wrote HTML session report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
