# Local LLM 7x+ Offline Coding-Agent Slowdown — Reproducible Roofline Diagnosis (Dec 2026)

Generated with [`infer-roofline`](https://themoonlightlabs.github.io/infer-roofline/) (`v0.3.1`, MIT) in response to live Dec 2026 developer reports of **7x+ long-session slowdowns in offline coding agents**.

## Reproduce Locally
```bash
for ctx in 4096 16384 32768 65536 131072; do
  python3 -m infer_roofline analyze \
    --model qwen2.5-32b --gpu rtx-4090-24gb \
    --context $ctx --concurrency 1 \
    --weight-dtype int4 --kv-dtype fp8 --nvme-offload
done
```

## Results: `qwen2.5-32b` (INT4 weights, FP8 KV) on RTX 4090 24GB

| Context | KV Cache (GB) | VRAM Spill (GB) | Regime | Decode ITL (ms) | tok/s | Slowdown vs 4K |
|---:|---:|---:|---|---:|---:|---:|
| 4K | 0.54 | 0.00 | `memory_bw_bound` | 20.82 | 48.0 | 1.00x |
| 16K | 2.15 | 0.00 | `memory_bw_bound` | 22.81 | 43.8 | 1.10x |
| 32K | 4.29 | 0.00 | `memory_bw_bound` | 25.48 | 39.2 | 1.22x |
| **64K** | **8.59** | **2.64** | **`nvme_offload_bound`** | **470.79** | **2.1** | **22.61x** |
| **128K** | **17.18** | **11.23** | **`nvme_offload_bound`** | **1913.10** | **0.5** | **91.89x** |

## Key Engineering Takeaway
- **Why offline coding agents suddenly crawl mid-session:** Up to 32K context, a 32B INT4 model + FP8 KV-cache stays inside 24GB VRAM (`0.00 GB` spill) and holds **39–48 tok/s**.
- **The 64K Cliff:** Crossing ~45K–64K context pushes KV-cache past remaining VRAM (`2.64 GB` spill), flipping decode from `memory_bw_bound` to `nvme_offload_bound` — a **22.6x latency cliff** (`48.0 -> 2.1 tok/s`).
- **Mitigations:** Compact agent history before 32K, quantize KV-cache to INT4/FP8, or adopt shared-layer KV (`--attention lastkv`) / MLA architectures.
