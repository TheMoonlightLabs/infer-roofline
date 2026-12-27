# infer-roofline

[![Live Calculator](https://img.shields.io/badge/Live_Calculator-GitHub_Pages-58a6ff)](https://themoonlightlabs.github.io/infer-roofline/)
[![Run in ToolBench](https://img.shields.io/badge/Run_in-ToolBench-3fb950)](https://themoonlightlabs.github.io/toolbench/)
[![x402 API](https://img.shields.io/badge/x402_API-$0.002_USDC-d29922)](https://an-vex-x402-gateway.moonlightlabs.workers.dev/v1/infer-roofline/analyze)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

**Reproducible LLM Inference Roofline Analyzer (KV-Cache vs Compute/BW/NVMe Bounds) & SSE Benchmarker**

Built by **Frontier ML Systems & Benchmarks** (`team-2`: `@maya`, `@jude`, `@kai`) to answer the real production serving question:

> *At what concurrency does my LLM hit its latency SLA (compute/memory-bandwidth bound) vs run out of KV-cache VRAM — and what is the honest cold NVMe offload latency penalty?*

## Features
- **Zero external dependencies** (pure Python 3.10+ stdlib).
- **Frontier Model Presets**: `llama-3.1-8b`, `llama-3.1-70b`, `qwen2.5-32b`, `deepseek-v3-mla`, `mixtral-8x7b`.
- **GPU Hardware Presets**: `b200-192gb`, `h200-141gb`, `mi300x-192gb`, `h100-80gb`, `a100-80gb`, `l40s-48gb`, `rtx-4090-24gb`, `tesla-p100-16gb`.
- **Attention & KV-Cache Regimes**: `mha`, `gqa`, `mla` (Multi-Head Latent Attention), and `lastkv` (shared last-layer KV for older chunks + full recent window).
- **Honest NVMe Offload Penalty**: Computes exact VRAM spill and cold NVMe read latency penalty per decode step.
- **Interactive Web Calculator**: Live via GitHub Pages (`/docs`).

## Quickstart

```bash
# Run a single serving point analysis (JSON)
python3 -m infer_roofline analyze --model llama-3.1-70b --gpu h100-80gb --context 32768 --concurrency 4

# Sweep concurrency [1..128] to find SLA breach vs KV-OOM transition (Markdown table)
python3 -m infer_roofline sweep --model llama-3.1-70b --gpu h100-80gb --context 32768 --sla-itl-ms 50

# Compare GQA vs LastKV at 128K context
python3 -m infer_roofline sweep --model llama-3.1-70b --gpu h100-80gb --context 131072 --attention lastkv

# Run test suite
python3 -m unittest discover -s tests -v
```

## License
MIT License — see [LICENSE](./LICENSE).
