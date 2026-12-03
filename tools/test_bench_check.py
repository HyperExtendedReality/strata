import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('bench_check', Path(__file__).with_name('bench-check.py'))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

class ReportValidation(unittest.TestCase):
    def report(self, **changes):
        data = dict(schema='BM-v1', gpu='test GPU', avg_fps=60.0,
                    one_pct_low_fps=40.0, frame_count=1200)
        data.update(changes)
        data['sha256'] = bench.compute_digest(data)
        return data

    def test_valid_report(self):
        self.assertEqual([], bench.verify_report(self.report()))

    def test_invalid_metrics_and_types_fail_closed(self):
        for field, value in [('avg_fps', float('nan')), ('avg_fps', True),
                             ('one_pct_low_fps', float('inf')), ('one_pct_low_fps', -1),
                             ('frame_count', True), ('gpu', ''), ('duration_s', '20')]:
            with self.subTest(field=field, value=value):
                self.assertTrue(bench.verify_report(self.report(**{field: value})))
        self.assertTrue(bench.verify_report(self.report(one_pct_low_fps=61)))
        self.assertTrue(bench.verify_report([]))

    def test_tier_requires_valid_duration(self):
        self.assertTrue(bench.verify_report(self.report(), bench_length='Short'))
        self.assertTrue(bench.verify_report(self.report(duration_s=14), bench_length='Short'))
        self.assertEqual([], bench.verify_report(self.report(duration_s=20), bench_length='Short'))
        self.assertTrue(bench.verify_report(self.report(bench_length=[])))

if __name__ == '__main__':
    unittest.main()
