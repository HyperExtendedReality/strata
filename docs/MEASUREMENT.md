# Standardized FPS Session Measurement & Benchmarking (`docs/MEASUREMENT.md`)

## Overview
Strata uses a standardized monitor CSV format (`frame,frame_ms,...`) and `tools/fps-session.py` to compute comparable performance metrics across hardware, drivers, and branches, paired with `scripts/game-abba.ps1`, `tools/ab_compare.py`, and the built-in `ram_watchdog` diagnostics.

## Quick Start
```bash
# Generate a synthetic demo CSV and summarize it
python tools/fps-session.py --monitor-demo demo.csv

# Summarize a recorded session
python tools/fps-session.py --csv session.csv --gpu "RX 7800 XT" --bench-length Medium
```

## Metrics Reported
- **avg_fps**: `1000.0 / mean(frame_ms)`
- **ten_pct_low_fps**: `1000.0 / mean(worst 10% frame_ms)`
- **one_pct_low_fps**: `1000.0 / mean(worst 1% frame_ms)`
- **zero_one_pct_low_fps**: `1000.0 / mean(worst 0.1% frame_ms)`
- **stutter counts**: frames exceeding `33.333 ms`, `50.0 ms`, and `150.0 ms`.

## Repeatable Scenarios & Run Discipline
To make benchmark results comparable across commits and machines:
1. **Isolated output & cache roots**: Pass explicit `-DataRoot` and `-CacheRoot` (or `STRATA_CACHE_DIR`) pointing to a clean temporary directory per scenario so prior shader/pipeline caches do not skew cold-start vs. warm-cache measurements.
2. **Bounded runs**: Use fixed frame counts or fixed wall-clock durations (e.g., 60s warmup + 120s capture) and record whether pipeline caches were cold or pre-warmed (`strata-cli warm --progress-json`).
3. **Sample counts**: Record at least **3 runs per configuration** for single-branch baselines. ABBA comparisons require at least 6 runs per arm in complete blocks; the exact sign test needs at least 6 non-tied blocks (12 runs per arm) to reach a two-sided 5% significance threshold.
4. **Environment metadata**: Always record commit SHA, OS version, GPU adapter + driver version (`strata-cli smoke --require-gpu`), power profile (AC power), resolution, and active `STRATA_*` switches alongside the CSV output.

## ABBA Comparison Protocol
For A/B comparisons, run complete A/B/B/A blocks via `scripts/game-abba.ps1`. The script records files in chronological order and refuses existing run files; the comparison tool checks their numbering and order. Names record the expected order, but are not independent proof of how runs were collected. Each block is an experimental unit: the tool compares its two mean run-level FPS values per arm and reports a two-sided exact sign test across blocks. This test assumes independent blocks and does not measure the size of uncertainty or prove causation. The comparison tool accepts `--warmup-seconds` to discard whole frames through a warmup period and `--min-duration-seconds` to require a minimum remaining capture duration for every run. It reports measured durations and rejects runs whose duration spread exceeds 5% of the shortest run; `--max-duration-spread` changes that relative limit. Ensure each guest run exits and the captured workloads are comparable. Report median and min/max deltas for `avg_fps`, `one_pct_low_fps`, and stutter counts separately; the comparison tool currently computes only average FPS.

The comparison report (`schema_version` 2) names its experimental unit and lists every block delta, the number of tied blocks, the median block delta and a distribution-free order-statistic confidence interval for that median. The interval needs at least 6 blocks to reach 95% coverage and is `null` below that; it assumes independent blocks, like the sign test. Zero-variance data produces a zero-width interval rather than an error. Treat an interval that spans zero as no demonstrated effect, whatever the mean delta.

## Report Verification
`tools/bench-check.py` verifies BM-v1 reports from `tools/fps-session.py`. BM-v1 is a closed schema: unknown fields are rejected, numbers must be finite, typed and mutually consistent (`avg_fps` against `frame_count` and `duration_s`, ordered low-percentile metrics, nested stutter counts that fit within `duration_s`), and inputs above 16 MiB are refused. The embedded `sha256` is computed over the report itself and `raw_log_sha256` over the raw log; both detect accidental changes but say nothing about who produced the run. Keep the raw CSV and log with the report so others can recompute it.

## Reproducible Reports
Use the GitHub issue forms in `.github/ISSUE_TEMPLATE/`: `bug_runtime.yml` for compatibility bugs and `performance_report.yml` for benchmark results or regressions. Both ask for the build, OS, GPU and driver, configuration and switches, reproduction steps and repeat counts; the performance form also asks for scenario, cache state, run counts, ABBA output and the verifier result. Attach only reviewed, redacted diagnostics.

## Opt-In Local Crash & Diagnostic Capture
- **Redacted support bundles**: Collect opt-in local diagnostics with `pwsh -NoProfile -File scripts/support-bundle.ps1 -Log <path> -Output support.zip`. User paths, filenames, and environment secrets are stripped by default.
- **Memory & watchdog telemetry**: Existing `ram_watchdog` and `strata-cli smoke` outputs can be saved into the isolated run directory to correlate frame-time spikes with host RAM/VRAM pressure.
