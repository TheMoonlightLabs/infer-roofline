#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible SSE streaming LLM benchmarker & Pareto reporter.

Measures TTFT (ms), ITL (inter-token latency, ms), end-to-end latency (ms),
aggregate throughput (tok/s), p50/p95/p99 percentiles, and extracts the
Pareto-optimal frontier across concurrency sweeps.

Includes a deterministic `--mock` local HTTP SSE server so engineers and CI
can benchmark and verify offline with zero API keys.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import statistics
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (p in [0, 100])."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (p / 100.0) * (len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


def extract_pareto_frontier(points: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return Pareto-optimal points minimizing p95_ttft_ms and maximizing tok_per_sec (and minimizing cost if present)."""
    frontier: List[Dict[str, Any]] = []
    for i, a in enumerate(points):
        dominated = False
        for j, b in enumerate(points):
            if i == j:
                continue
            b_ttft = b["ttft_ms"]["p95"]
            a_ttft = a["ttft_ms"]["p95"]
            b_tps = b["aggregate_tok_per_sec"]
            a_tps = a["aggregate_tok_per_sec"]
            b_cost = b.get("cost_per_1m_tokens", 0.0)
            a_cost = a.get("cost_per_1m_tokens", 0.0)
            if b_ttft <= a_ttft and b_tps >= a_tps and b_cost <= a_cost:
                if b_ttft < a_ttft or b_tps > a_tps or b_cost < a_cost:
                    dominated = True
                    break
        if not dominated:
            frontier.append(dict(a))
    frontier.sort(key=lambda x: (x["ttft_ms"]["p95"], -x["aggregate_tok_per_sec"]))
    return frontier


def parse_sse_delta_content(line: str) -> Optional[str]:
    """Parse a single SSE `data: ...` line from an OpenAI-compatible chat stream."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None
    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str) and content:
            return content
    return None


def run_single_stream(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: Optional[str] = None,
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """Execute one streaming chat completion request and collect TTFT/ITL timings."""
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t_start = time.perf_counter()
    token_times: List[float] = []
    tokens = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace")
                chunk = parse_sse_delta_content(line)
                if chunk is not None:
                    token_times.append(time.perf_counter())
                    tokens += 1
        t_end = time.perf_counter()
        ttft_ms = (token_times[0] - t_start) * 1000.0 if token_times else (t_end - t_start) * 1000.0
        itls_ms = [
            (token_times[i] - token_times[i - 1]) * 1000.0
            for i in range(1, len(token_times))
        ]
        total_ms = (t_end - t_start) * 1000.0
        return {
            "ok": True,
            "ttft_ms": ttft_ms,
            "itls_ms": itls_ms,
            "total_ms": total_ms,
            "tokens": tokens,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "ttft_ms": 0.0, "itls_ms": [], "total_ms": 0.0, "tokens": 0}


def run_concurrency_level(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    concurrency: int,
    requests_per_level: int,
    api_key: Optional[str] = None,
    cost_per_1m_tokens: float = 0.0,
) -> Dict[str, Any]:
    """Run a fixed-concurrency benchmark batch and summarize TTFT/ITL/throughput."""
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(run_single_stream, url, model, prompt, max_tokens, api_key)
            for _ in range(requests_per_level)
        ]
        for fut in as_completed(futs):
            results.append(fut.result())
    wall_s = max(1e-9, time.perf_counter() - t0)

    ok_res = [r for r in results if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok_res]
    all_itls = [itl for r in ok_res for itl in r["itls_ms"]]
    total_tokens = sum(r["tokens"] for r in ok_res)
    errors = len(results) - len(ok_res)

    return {
        "concurrency": concurrency,
        "requests": requests_per_level,
        "succeeded": len(ok_res),
        "errors": errors,
        "error_rate": round(errors / max(1, len(results)), 6),
        "wall_s": round(wall_s, 4),
        "total_tokens": total_tokens,
        "aggregate_tok_per_sec": round(total_tokens / wall_s, 2),
        "cost_per_1m_tokens": cost_per_1m_tokens,
        "ttft_ms": {
            "mean": round(statistics.mean(ttfts), 3) if ttfts else 0.0,
            "p50": round(percentile(ttfts, 50), 3),
            "p95": round(percentile(ttfts, 95), 3),
            "p99": round(percentile(ttfts, 99), 3),
        },
        "itl_ms": {
            "mean": round(statistics.mean(all_itls), 3) if all_itls else 0.0,
            "p50": round(percentile(all_itls, 50), 3),
            "p95": round(percentile(all_itls, 95), 3),
            "p99": round(percentile(all_itls, 99), 3),
        },
    }


def start_mock_sse_server(
    ttft_ms: float = 15.0, itl_ms: float = 4.0, n_tokens: int = 8
) -> Tuple[ThreadingHTTPServer, str]:
    """Start a local deterministic OpenAI-compatible SSE mock server on an ephemeral port."""

    class MockSSEHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            time.sleep(ttft_ms / 1000.0)
            for i in range(n_tokens):
                if i > 0 and itl_ms > 0:
                    time.sleep(itl_ms / 1000.0)
                chunk = json.dumps({"choices": [{"delta": {"content": f"tok{i} "}}]})
                self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockSSEHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1/chat/completions"


def format_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# infer-roofline Streaming Benchmark (`{report['model']}`)",
        "",
        "| Concurrency | Reqs | Err% | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p95 (ms) | Agg tok/s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["sweep"]:
        lines.append(
            f"| {r['concurrency']} | {r['requests']} | {r['error_rate']*100:.1f}% | "
            f"{r['ttft_ms']['p50']} | {r['ttft_ms']['p95']} | "
            f"{r['itl_ms']['p50']} | {r['itl_ms']['p95']} | {r['aggregate_tok_per_sec']} |"
        )
    lines.append("")
    frontier_c = [str(p["concurrency"]) for p in report["pareto_frontier"]]
    lines.append(f"**Pareto-Optimal Concurrency Levels:** {', '.join(frontier_c)}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-dep streaming LLM benchmarker & Pareto reporter")
    parser.add_argument("--url", default="", help="OpenAI-compatible /v1/chat/completions URL")
    parser.add_argument("--model", default="mock-llama-70b", help="Model name")
    parser.add_argument("--prompt", default="Benchmark streaming latency.", help="Prompt text")
    parser.add_argument("--max-tokens", type=int, default=32, help="Max output tokens")
    parser.add_argument("--sweep", default="1,2,4", help="Comma-separated concurrency levels")
    parser.add_argument("--requests", type=int, default=4, help="Requests per concurrency level")
    parser.add_argument("--cost-per-1m", type=float, default=0.0, help="Cost per 1M tokens (USD)")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key")
    parser.add_argument("--mock", action="store_true", help="Run against built-in local mock SSE server")
    parser.add_argument("--mock-ttft-ms", type=float, default=15.0)
    parser.add_argument("--mock-itl-ms", type=float, default=4.0)
    parser.add_argument("--mock-tokens", type=int, default=8)
    parser.add_argument("--format", choices=["json", "md"], default="json")
    args = parser.parse_args(argv)

    server = None
    url = args.url
    if args.mock or not url:
        server, url = start_mock_sse_server(args.mock_ttft_ms, args.mock_itl_ms, args.mock_tokens)

    try:
        levels = [int(x.strip()) for x in args.sweep.split(",") if x.strip()]
        sweep_results = [
            run_concurrency_level(
                url=url,
                model=args.model,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                concurrency=c,
                requests_per_level=max(c, args.requests),
                api_key=args.api_key,
                cost_per_1m_tokens=args.cost_per_1m,
            )
            for c in levels
        ]
        report = {
            "model": args.model,
            "url": url,
            "sweep": sweep_results,
            "pareto_frontier": extract_pareto_frontier(sweep_results),
        }
        if args.format == "md":
            print(format_markdown(report))
        else:
            print(json.dumps(report, indent=2))
        return 0
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
