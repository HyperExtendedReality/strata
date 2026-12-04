import importlib.util
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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
        self.assertTrue(bench.verify_report(
            self.report(duration_s=20, bench_length='Marathon'), bench_length='Short'))
        self.assertTrue(bench.verify_report(
            self.report(duration_s=20, bench_length=[]), bench_length='Short'))

    def test_frame_count_duration_and_rounded_fps_must_agree(self):
        self.assertEqual([], bench.verify_report(self.report(
            frame_count=1000, duration_s=16.6667, avg_fps=60.0)))
        self.assertTrue(bench.verify_report(self.report(
            frame_count=1200, duration_s=100, avg_fps=60.0)))

    def test_optional_metrics_are_typed_and_internally_consistent(self):
        metrics = dict(ten_pct_low_fps=50, zero_one_pct_low_fps=30,
                       stutter_gt_33ms=20, stutter_gt_50ms=10, stutter_gt_150ms=2)
        self.assertEqual([], bench.verify_report(self.report(**metrics)))
        for field, value in [('ten_pct_low_fps', 61), ('zero_one_pct_low_fps', 41),
                             ('ten_pct_low_fps', True), ('stutter_gt_33ms', -1),
                             ('stutter_gt_50ms', 21), ('stutter_gt_150ms', 1201),
                             ('stutter_gt_150ms', 1.5)]:
            with self.subTest(field=field, value=value):
                self.assertTrue(bench.verify_report(self.report(**(metrics | {field: value}))))

    def test_raw_log_digest_requires_valid_value_and_evidence(self):
        self.assertTrue(bench.verify_report(self.report(raw_log_sha256='bad')))
        self.assertTrue(bench.verify_report(self.report(raw_log_sha256='a' * 64)))
        raw = b'benchmark log\r\n'
        import hashlib
        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual([], bench.verify_report(self.report(raw_log_sha256=digest), raw_bytes=raw))
        self.assertTrue(bench.verify_report(self.report(raw_log_sha256=digest), raw_bytes=b'other'))

    def test_raw_log_file_is_bounded_and_hashes_exact_bytes(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory, patch.object(bench, 'MAX_INPUT_BYTES', 8):
            path = Path(directory) / 'raw.log'
            path.write_bytes(b'\xef\xbb\xbfhi\r\n!')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual([], bench.verify_report(self.report(raw_log_sha256=digest), raw_log_path=path))
            path.write_bytes(b'x' * 9)
            with self.assertRaisesRegex(ValueError, 'raw log exceeds'):
                bench.verify_report(self.report(raw_log_sha256=digest), raw_log_path=path)

    def test_cli_reports_bad_input_and_continues_to_next_report(self):
        with tempfile.TemporaryDirectory() as directory:
            broken = Path(directory) / 'broken.json'
            valid = Path(directory) / 'valid.json'
            broken.write_text('{invalid', encoding='utf-8')
            valid.write_text(json.dumps(self.report()), encoding='utf-8')
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                self.assertEqual(1, bench.main(['bench-check', str(broken), str(valid)]))
            self.assertIn('FAIL', stderr.getvalue())
            self.assertIn('OK', stdout.getvalue())

    def test_ambiguous_or_nonfinite_json_rejected_even_in_extra_fields(self):
        for payload in (b'{"gpu":"one","gpu":"two"}',
                        b'{"nested":{"x":1,"x":2}}',
                        b'{"extra":NaN}', b'{"extra":Infinity}',
                        b'{"extra":1e999}'):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    bench.extract_wrapped_json(payload)
                with self.assertRaises(ValueError):
                    bench.extract_wrapped_json(b'log\n' + payload + b'\nend')

class SchemaAndConsistency(unittest.TestCase):
    def report(self, **changes):
        data = dict(schema='BM-v1', gpu='test GPU', avg_fps=60.0,
                    one_pct_low_fps=40.0, frame_count=1200, duration_s=20.0)
        data.update(changes)
        data['sha256'] = bench.compute_digest(data)
        return data

    def test_unknown_fields_and_malformed_digest_rejected(self):
        errors = bench.verify_report(self.report(duration=20.0))
        self.assertTrue(any('unknown field' in e for e in errors), errors)
        data = self.report()
        data['sha256'] = data['sha256'].upper()
        self.assertTrue(any('lowercase' in e for e in bench.verify_report(data)))
        data['sha256'] = 5
        self.assertTrue(bench.verify_report(data))

    def test_stutter_counts_bounded_by_duration(self):
        self.assertEqual([], bench.verify_report(self.report(stutter_gt_150ms=100)))
        # 200 frames over 150 ms need more than 20 s.
        errors = bench.verify_report(self.report(
            stutter_gt_33ms=200, stutter_gt_50ms=200, stutter_gt_150ms=200))
        self.assertTrue(any('inconsistent with duration_s' in e for e in errors), errors)

    def test_synthetic_session_report_verifies(self):
        # A report produced the way fps-session.py does (known frame times).
        frame_ms = [16.0] * 990 + [40.0] * 10
        duration = sum(frame_ms) / 1000.0
        data = self.report(frame_count=len(frame_ms), duration_s=duration,
                           avg_fps=round(len(frame_ms) / duration, 3),
                           one_pct_low_fps=25.0, stutter_gt_33ms=10,
                           stutter_gt_50ms=0, stutter_gt_150ms=0)
        self.assertEqual([], bench.verify_report(data))

    def test_oversized_input_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            big = Path(directory) / 'big.json'
            with big.open('wb') as stream:
                stream.truncate(bench.MAX_INPUT_BYTES + 1)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(1, bench.main(['bench-check', str(big)]))
            self.assertIn('exceeds', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
