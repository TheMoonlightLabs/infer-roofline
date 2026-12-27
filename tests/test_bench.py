"""Unit tests for infer_roofline streaming SSE benchmarker."""

import json
import subprocess
import sys
import unittest

from infer_roofline.bench import percentile, run_benchmark


class TestStreamingBench(unittest.TestCase):
    def test_percentile_interpolation(self):
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)
        self.assertEqual(percentile([], 95), 0.0)

    def test_mock_streaming_benchmark(self):
        res = run_benchmark(mock=True, requests_count=4, concurrency=2, max_tokens=16)
        s = res["summary"]
        self.assertEqual(s["completed"], 4)
        self.assertEqual(s["failed"], 0)
        self.assertEqual(s["total_tokens"], 64)
        self.assertGreater(s["aggregate_tok_s"], 10.0)
        self.assertGreater(s["ttft_ms"]["p50"], 0.0)
        self.assertGreater(s["itl_ms"]["p95"], 0.0)

    def test_cli_bench_mock(self):
        proc = subprocess.run(
            [sys.executable, "-m", "infer_roofline", "bench", "--mock", "--requests", "3", "--concurrency", "2"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["summary"]["completed"], 3)
        self.assertEqual(data["summary"]["failed"], 0)


if __name__ == "__main__":
    unittest.main()
