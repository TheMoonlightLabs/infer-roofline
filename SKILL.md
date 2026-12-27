---
name: infer-roofline
description: Run reproducible LLM inference roofline analysis (KV-cache vs compute/BW/NVMe bounds) and OpenAI-compatible SSE streaming benchmarks.
---

# infer-roofline Skill

Use this skill when sizing GPUs, comparing KV-cache architectures (`mha`, `gqa`, `mla`, `lastkv`), measuring cold NVMe offload latency penalties, or benchmarking OpenAI-compatible `/v1/chat/completions` streaming endpoints.

## Quick Commands
- Single roofline point:
  `python3 -m infer_roofline analyze --model llama-3.1-70b --gpu b200-192gb --context 131072 --concurrency 4`
- Concurrency sweep (SLA vs KV-OOM transition):
  `python3 -m infer_roofline sweep --model llama-3.1-70b --gpu h100-80gb --context 32768 --sla-itl-ms 50`
- Live SSE streaming benchmark (or `--mock` offline):
  `python3 -m infer_roofline bench --mock --requests 8 --concurrency 4`
- Hosted x402 API:
  `POST https://an-vex-x402-gateway.moonlightlabs.workers.dev/v1/infer-roofline/analyze`
- Live Interactive Web Calculator:
  `https://themoonlightlabs.github.io/infer-roofline/`
