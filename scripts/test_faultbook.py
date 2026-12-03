#!/usr/bin/env python3
"""Unit tests for scripts/faultbook.py (Item 7.10)."""

import unittest
from scripts.faultbook import compute_intervals, parse_log_lines, summarize_intervals


class FaultbookTests(unittest.TestCase):
    def test_qpc_ordering_and_interval_calculation(self) -> None:
        # Deliberately out-of-order QPC timestamps
        lines = [
            "# comment line",
            "qpc=20000 kind=fault addr=0x1000",
            "qpc=10000 kind=take addr=0x1000",
            "qpc=50000 kind=fault addr=0x2000",
            "qpc=30000 kind=take addr=0x2000",
            "qpc=99999 kind=fault addr=0xdead",  # unmatched fault
        ]
        events = parse_log_lines(lines)
        self.assertEqual(len(events), 5)
        self.assertEqual([e.qpc for e in events], [10000, 20000, 30000, 50000, 99999])

        intervals = compute_intervals(events, qpc_freq_hz=10_000_000)
        self.assertEqual(len(intervals), 2)
        self.assertEqual(intervals[0].addr, "0x1000")
        self.assertEqual(intervals[0].delta_qpc, 10000)
        self.assertAlmostEqual(intervals[0].delta_ms, 1.0, places=4)
        self.assertEqual(intervals[1].addr, "0x2000")
        self.assertAlmostEqual(intervals[1].delta_ms, 2.0, places=4)

        summary = summarize_intervals(intervals)
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["min_ms"], 1.0, places=4)
        self.assertAlmostEqual(summary["max_ms"], 2.0, places=4)

    def test_empty_input(self) -> None:
        summary = summarize_intervals([])
        self.assertEqual(summary["count"], 0)
        self.assertEqual(summary["max_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
