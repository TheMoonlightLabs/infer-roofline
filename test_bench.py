import unittest
import bench


class TestInferRooflineBench(unittest.TestCase):
    def test_percentile_edge_cases(self) -> None:
        self.assertEqual(bench.percentile([], 50), 0.0)
        self.assertEqual(bench.percentile([42.0], 95), 42.0)
        self.assertAlmostEqual(bench.percentile([10, 20, 30, 40, 50], 50), 30.0)
        self.assertAlmostEqual(bench.percentile([50, 10, 40, 20, 30], 95), 48.0)

    def test_parse_sse_delta_content(self) -> None:
        self.assertIsNone(bench.parse_sse_delta_content(""))
        self.assertIsNone(bench.parse_sse_delta_content("data: [DONE]"))
        self.assertEqual(
            bench.parse_sse_delta_content('data: {"choices":[{"delta":{"content":"hello"}}]}'),
            "hello",
        )

    def test_pareto_frontier(self) -> None:
        pts = [
            {"concurrency": 1, "ttft_ms": {"p95": 20.0}, "aggregate_tok_per_sec": 100.0},
            {"concurrency": 2, "ttft_ms": {"p95": 25.0}, "aggregate_tok_per_sec": 180.0},
            {"concurrency": 3, "ttft_ms": {"p95": 30.0}, "aggregate_tok_per_sec": 150.0},  # dominated by c=2
            {"concurrency": 4, "ttft_ms": {"p95": 40.0}, "aggregate_tok_per_sec": 300.0},
        ]
        frontier = bench.extract_pareto_frontier(pts)
        self.assertEqual([p["concurrency"] for p in frontier], [1, 2, 4])

    def test_mock_sse_end_to_end_sweep(self) -> None:
        server, url = bench.start_mock_sse_server(ttft_ms=10.0, itl_ms=2.0, n_tokens=5)
        try:
            res = bench.run_concurrency_level(
                url=url,
                model="test-model",
                prompt="hi",
                max_tokens=5,
                concurrency=2,
                requests_per_level=4,
            )
            self.assertEqual(res["succeeded"], 4)
            self.assertEqual(res["errors"], 0)
            self.assertEqual(res["total_tokens"], 20)
            self.assertGreater(res["ttft_ms"]["p50"], 5.0)
            self.assertGreater(res["aggregate_tok_per_sec"], 0.0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
