"""Command-line interface for infer-roofline."""

import argparse
import json
import sys
from typing import List, Optional

from .bench import run_benchmark
from .models import GPUS, MODELS
from .roofline import analyze_roofline, sweep_concurrency


def _format_sweep_md(result: dict) -> str:
    lines = [
        f"**Verdict:** {result['summary']['bottleneck_verdict']}",
        f"- First SLA breach concurrency: `{result['summary']['first_sla_breach_concurrency']}`",
        f"- First KV/VRAM OOM concurrency: `{result['summary']['first_kv_oom_concurrency']}`",
        "",
        "| Concurrency | Regime | KV Cache (GB) | Decode ITL (ms) | Aggregate tok/s | Meets SLA |",
        "|---:|---|---:|---:|---:|:---:|",
    ]
    for r in result["sweep"]:
        ok = "YES" if r["meets_itl_sla"] else "NO"
        lines.append(
            f"| {r['concurrency']} | `{r['regime']}` | {r['kv_cache_gb']:.2f} | "
            f"{r['decode_itl_ms']:.2f} | {r['aggregate_tok_s']:.1f} | {ok} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="infer-roofline",
        description="Reproducible LLM inference roofline analyzer (KV-cache vs compute/BW/NVMe bounds).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("presets", help="List built-in LLM model and GPU presets")

    for name in ("analyze", "sweep"):
        sp = sub.add_parser(name, help=f"Run roofline {name}")
        sp.add_argument("--model", default="llama-3.1-70b", choices=sorted(MODELS))
        sp.add_argument("--gpu", default="h100-80gb", choices=sorted(GPUS))
        sp.add_argument("--num-gpus", type=int, default=1)
        sp.add_argument("--context", type=int, default=8192)
        sp.add_argument("--weight-dtype", default="fp8", choices=["fp16", "bf16", "fp8", "int8", "int4"])
        sp.add_argument("--kv-dtype", default="fp8", choices=["fp16", "bf16", "fp8", "int8", "int4"])
        sp.add_argument("--attention", default=None, choices=["mha", "gqa", "mla", "lastkv"])
        sp.add_argument("--nvme-offload", action="store_true")
        sp.add_argument("--sla-itl-ms", type=float, default=50.0)
        sp.add_argument("--json", action="store_true", dest="as_json")
        if name == "analyze":
            sp.add_argument("--concurrency", type=int, default=1)
        else:
            sp.add_argument("--concurrencies", default="1,2,4,8,16,32,64,128")

    bp = sub.add_parser("bench", help="Benchmark a live OpenAI-compatible SSE endpoint (or --mock)")
    bp.add_argument("--url", default=None, help="Full /v1/chat/completions URL")
    bp.add_argument("--model", default="llama-3.1-8b")
    bp.add_argument("--requests", type=int, default=8)
    bp.add_argument("--concurrency", type=int, default=4)
    bp.add_argument("--max-tokens", type=int, default=32)
    bp.add_argument("--api-key", default=None)
    bp.add_argument("--mock", action="store_true", help="Run against local deterministic mock SSE server")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "presets":
        out = {
            "models": {k: v.to_dict() for k, v in MODELS.items()},
            "gpus": {k: v.to_dict() for k, v in GPUS.items()},
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "bench":
        res = run_benchmark(
            url=args.url,
            model=args.model,
            requests_count=args.requests,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            api_key=args.api_key,
            mock=args.mock,
        )
        print(json.dumps(res, indent=2))
        return 0

    common = dict(
        model_key=args.model,
        gpu_key=args.gpu,
        num_gpus=args.num_gpus,
        context_len=args.context,
        weight_dtype=args.weight_dtype,
        kv_dtype=args.kv_dtype,
        attention_override=args.attention,
        nvme_offload=args.nvme_offload,
        sla_itl_ms=args.sla_itl_ms,
    )

    if args.command == "analyze":
        res = analyze_roofline(concurrency=args.concurrency, **common)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "sweep":
        levels = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
        res = sweep_concurrency(concurrencies=levels, **common)
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            print(_format_sweep_md(res))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
