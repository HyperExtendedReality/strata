#!/usr/bin/env python3
"""Unit tests for tools/fps-session.py, tools/memory_watchdog.py, and tools/ab_compare.py."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


fps_session = _load_module("fps_session", "fps-session.py")
bench_check = _load_module("bench_check", "bench-check.py")
memory_watchdog = _load_module("memory_watchdog", "memory_watchdog.py")
ab_compare = _load_module("ab_compare", "ab_compare.py")


class TestFpsSession(unittest.TestCase):
    def test_demo_csv_and_summarize(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "demo.csv"
            fps_session.write_demo_csv(csv_path, frames=120)
            summary = fps_session.summarize_csv(csv_path)
            self.assertEqual(summary["frame_count"], 120)
            self.assertAlmostEqual(summary["duration_s"], (117 * 16.67 + 3 * 25.0) / 1000)
            self.assertGreater(summary["avg_fps"], 55.0)
            self.assertGreater(summary["one_pct_low_fps"], 35.0)

    def test_invalid_frame_times_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "invalid.csv"
            for value in ("nan", "inf", "0", "-1"):
                with self.subTest(value=value):
                    csv_path.write_text(f"frame,frame_ms\n1,16\n2,{value}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "row 3"):
                        fps_session.summarize_csv(csv_path)

    def test_summarized_capture_satisfies_duration_tier(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "capture.csv"
            fps_session.write_demo_csv(csv_path, frames=1200)
            report = {"schema": "BM-v1", "gpu": "test", "bench_length": "Short",
                      **fps_session.summarize_csv(csv_path)}
            report["sha256"] = bench_check.compute_digest(report)
            self.assertEqual([], bench_check.verify_report(report))

    def test_compare_sessions(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.csv"
            b = Path(td) / "b.csv"
            fps_session.write_demo_csv(a, frames=80)
            fps_session.write_demo_csv(b, frames=80)
            cmp_res = fps_session.compare_sessions(a, b)
            self.assertEqual(cmp_res["delta_avg_fps"], 0.0)

    def test_memory_watchdog_slope(self):
        # 60 MiB/min growth: (0s, 1000 MiB) -> (60s, 1060 MiB) -> (120s, 1120 MiB)
        slope = memory_watchdog.compute_growth_slope_mib_per_min(
            [(0.0, 1000.0), (60.0, 1060.0), (120.0, 1120.0)]
        )
        self.assertAlmostEqual(slope, 60.0, places=2)

    def test_ab_compare_abba(self):
        res = ab_compare.compare_abba([60.0] * 12, [66.0] * 12)
        self.assertEqual(res["pairs"], 12)
        self.assertEqual(res["abba_blocks"], 6)
        self.assertGreater(res["delta_fps"], 5.0)
        self.assertTrue(res["significant"])

    def test_abba_rejects_bad_data_and_small_sample_significance(self):
        self.assertFalse(ab_compare.compare_abba([60.] * 6, [66.] * 6)["significant"])
        self.assertEqual(ab_compare.compare_abba([60.] * 6, [60.] * 6)["p_value"], 1.0)
        for a, b in [([60.] * 6, [60.] * 5), ([float('nan')] * 6, [60.] * 6),
                     ([60.] * 6, [float('inf')] * 6)]:
            with self.assertRaises(ValueError):
                ab_compare.compare_abba(a, b)

    def test_abba_order_and_input_validation(self):
        with tempfile.TemporaryDirectory() as td:
            paths = [Path(td) / f"run_{i:02d}_{'ABBA'[(i-1)%4]}.csv" for i in range(1, 13)]
            for p in paths:
                p.write_text('frame,frame_ms\n1,16\n', encoding='utf-8')
            a, b = ab_compare.ordered_runs(paths)
            self.assertEqual((len(a), len(b)), (6, 6))
            with self.assertRaises(ValueError):
                ab_compare.ordered_runs(paths[:-1])
            with self.assertRaises(ValueError):
                ab_compare.ordered_runs([paths[1], paths[0], *paths[2:]])
            paths[0].write_text('frame,frame_ms\n1,nan\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                ab_compare.load_arm_fps([paths[0]])


if __name__ == "__main__":
    unittest.main()
