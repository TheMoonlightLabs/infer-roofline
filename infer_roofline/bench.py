"""Zero-dependency OpenAI-compatible SSE streaming benchmarker (TTFT, ITL p50/p95/p99, tok/s)."""

import concurrent.futures
import http.server
import json
import math
import socketserver
import threading
import time
import urllib.request
from typing import Dict, List, Optional


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


class _MockSSEHandler(http.server.BaseHTTPRequestHandler):
    ttft_ms: float = 15.0
    itl_ms: float = 4.0
    tokens: int = 16

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        time.sleep(self.ttft_ms / 1000.0)
        for i in range(self.tokens):
            chunk = {"choices": [{"delta": {"content": f"tok{i} "}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()
            if i < self.tokens - 1:
                time.sleep(self.itl_ms / 1000.0)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _single_stream_request(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: Optional[str],
    timeout_s: float,
) -> Dict[str, object]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    prev_tok_t: Optional[float] = None
    itls: List[float] = []
    tokens = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif prev_tok_t is not None:
                        itls.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
                    tokens += 1
        t_end = time.perf_counter()
        ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t_end - t0) * 1000.0)
        return {
            "ok": True,
            "ttft_ms": ttft_ms,
            "total_ms": (t_end - t0) * 1000.0,
            "itls_ms": itls,
            "tokens": tokens,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "ttft_ms": 0.0, "total_ms": 0.0, "itls_ms": [], "tokens": 0}


def run_benchmark(
    url: Optional[str] = None,
    model: str = "llama-3.1-8b",
    prompt: str = "Explain LLM KV cache roofline bottlenecks concisely.",
    max_tokens: int = 32,
    requests_count: int = 8,
    concurrency: int = 4,
    api_key: Optional[str] = None,
    timeout_s: float = 30.0,
    mock: bool = False,
) -> dict:
    """Run concurrent streaming SSE requests against an OpenAI-compatible endpoint or local mock."""
    server = None
    thread = None
    target_url = url
    if mock:
        server = _ThreadedTCPServer(("127.0.0.1", 0), _MockSSEHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        target_url = f"http://127.0.0.1:{port}/v1/chat/completions"

    if not target_url:
        raise ValueError("Provide --url or --mock")

    t_wall0 = time.perf_counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [
                pool.submit(_single_stream_request, target_url, model, prompt, max_tokens, api_key, timeout_s)
                for _ in range(requests_count)
            ]
            results = [f.result() for f in futs]
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

    wall_s = max(time.perf_counter() - t_wall0, 1e-6)
    ok_rows = [r for r in results if r["ok"]]
    ttfts = [float(r["ttft_ms"]) for r in ok_rows]
    all_itls: List[float] = []
    total_tokens = 0
    for r in ok_rows:
        all_itls.extend(r["itls_ms"])
        total_tokens += int(r["tokens"])

    return {
        "config": {
            "url": "mock://local-sse" if mock else target_url,
            "model": model,
            "requests": requests_count,
            "concurrency": concurrency,
            "max_tokens": max_tokens,
        },
        "summary": {
            "completed": len(ok_rows),
            "failed": len(results) - len(ok_rows),
            "error_rate": round((len(results) - len(ok_rows)) / max(1, len(results)), 4),
            "total_tokens": total_tokens,
            "wall_time_s": round(wall_s, 3),
            "aggregate_tok_s": round(total_tokens / wall_s, 2),
            "ttft_ms": {
                "p50": round(percentile(ttfts, 50), 2),
                "p95": round(percentile(ttfts, 95), 2),
                "p99": round(percentile(ttfts, 99), 2),
            },
            "itl_ms": {
                "p50": round(percentile(all_itls, 50), 2),
                "p95": round(percentile(all_itls, 95), 2),
                "p99": round(percentile(all_itls, 99), 2),
            },
        },
    }
