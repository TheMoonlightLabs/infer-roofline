"""Analytical LLM inference roofline, KV-cache, and NVMe offload engine."""

from typing import Iterable, List, Optional

from .models import GPUS, MODELS, ModelConfig

DTYPE_BYTES = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}
VALID_ATTN = {"mha", "gqa", "mla", "lastkv"}


def kv_bytes_per_token(
    model: ModelConfig,
    kv_dtype: str = "fp8",
    attention_override: Optional[str] = None,
    context_len: int = 4096,
    lastkv_recent_window: int = 2048,
) -> float:
    """Compute effective KV-cache bytes per token for MHA/GQA, MLA, or LastKV."""
    dtype = kv_dtype.lower()
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"Unsupported kv_dtype '{kv_dtype}'. Valid: {sorted(DTYPE_BYTES)}")
    b = DTYPE_BYTES[dtype]
    attn = (attention_override or model.attention_type).lower()
    if attn not in VALID_ATTN:
        raise ValueError(f"Unsupported attention_type '{attn}'. Valid: {sorted(VALID_ATTN)}")

    if attn == "mla" and model.mla_kv_lora_rank > 0:
        return float(model.layers * model.mla_kv_lora_rank * b)

    kv_heads = model.num_heads if attn == "mha" else model.num_kv_heads
    per_layer_bytes = 2.0 * kv_heads * model.head_dim * b

    if attn == "lastkv":
        # LastKV: full KV for recent window, shared last-layer KV for older tokens
        recent = min(max(context_len, 1), max(lastkv_recent_window, 0))
        older = max(0, context_len - recent)
        total = recent * model.layers * per_layer_bytes + older * per_layer_bytes
        return total / max(context_len, 1)

    return float(model.layers * per_layer_bytes)


def analyze_roofline(
    model_key: str = "llama-3.1-70b",
    gpu_key: str = "h100-80gb",
    context_len: int = 8192,
    concurrency: int = 1,
    weight_dtype: str = "fp8",
    kv_dtype: str = "fp8",
    attention_override: Optional[str] = None,
    nvme_offload: bool = False,
    sla_itl_ms: float = 50.0,
    num_gpus: int = 1,
    compute_util: float = 0.65,
    bw_util: float = 0.80,
) -> dict:
    """Run deterministic analytical roofline analysis for a single serving point."""
    mk = model_key.lower()
    gk = gpu_key.lower()
    if mk not in MODELS:
        raise ValueError(f"Unknown model '{model_key}'. Valid: {sorted(MODELS)}")
    if gk not in GPUS:
        raise ValueError(f"Unknown gpu '{gpu_key}'. Valid: {sorted(GPUS)}")
    if context_len < 1:
        raise ValueError("context_len must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if num_gpus < 1:
        raise ValueError("num_gpus must be >= 1")

    wd = weight_dtype.lower()
    kd = kv_dtype.lower()
    if wd not in DTYPE_BYTES:
        raise ValueError(f"Unsupported weight_dtype '{weight_dtype}'")
    if kd not in DTYPE_BYTES:
        raise ValueError(f"Unsupported kv_dtype '{kv_dtype}'")

    model = MODELS[mk]
    gpu = GPUS[gk]

    total_vram_gb = gpu.vram_gb * num_gpus
    weight_vram_gb = (model.total_params_b * 1e9 * DTYPE_BYTES[wd]) / 1e9
    kv_per_tok_bytes = kv_bytes_per_token(model, kd, attention_override, context_len)
    kv_vram_gb = (kv_per_tok_bytes * context_len * concurrency) / 1e9
    activation_overhead_gb = 0.08 * weight_vram_gb + 0.5 * num_gpus
    total_required_gb = weight_vram_gb + kv_vram_gb + activation_overhead_gb
    vram_spill_gb = max(0.0, total_required_gb - total_vram_gb)

    peak_tflops = gpu.fp8_tflops if wd in {"fp8", "int8"} else gpu.fp16_tflops
    eff_tflops = peak_tflops * num_gpus * compute_util
    eff_bw_gb_s = gpu.mem_bw_gb_s * num_gpus * bw_util

    # Prefill TTFT (compute-heavy)
    prefill_flops = 2.0 * model.active_params_b * 1e9 * context_len * concurrency
    prefill_ttft_ms = (prefill_flops / (eff_tflops * 1e12)) * 1000.0

    # Decode step (1 token per concurrent sequence)
    decode_flops = 2.0 * model.active_params_b * 1e9 * concurrency
    decode_compute_ms = (decode_flops / (eff_tflops * 1e12)) * 1000.0
    active_weight_gb = (model.active_params_b * 1e9 * DTYPE_BYTES[wd]) / 1e9
    decode_bytes_gb = active_weight_gb + kv_vram_gb
    decode_bw_ms = (decode_bytes_gb / eff_bw_gb_s) * 1000.0

    nvme_penalty_ms = (vram_spill_gb / gpu.nvme_bw_gb_s) * 1000.0 if (vram_spill_gb > 0 and nvme_offload) else 0.0
    itl_ms = max(decode_compute_ms, decode_bw_ms) + nvme_penalty_ms
    per_user_tok_s = 1000.0 / itl_ms if itl_ms > 0 else 0.0
    aggregate_tok_s = (concurrency * 1000.0) / itl_ms if itl_ms > 0 else 0.0
    arithmetic_intensity = decode_flops / (decode_bytes_gb * 1e9) if decode_bytes_gb > 0 else 0.0

    if weight_vram_gb + activation_overhead_gb > total_vram_gb:
        regime = "weights_oom"
    elif vram_spill_gb > 0 and not nvme_offload:
        regime = "kv_capacity_oom"
    elif nvme_penalty_ms > max(decode_compute_ms, decode_bw_ms):
        regime = "nvme_offload_bound"
    elif decode_compute_ms >= decode_bw_ms:
        regime = "compute_bound"
    else:
        regime = "memory_bw_bound"

    meets_sla = regime not in {"weights_oom", "kv_capacity_oom"} and itl_ms <= sla_itl_ms

    return {
        "config": {
            "model": mk,
            "gpu": gk,
            "num_gpus": num_gpus,
            "context_len": context_len,
            "concurrency": concurrency,
            "weight_dtype": wd,
            "kv_dtype": kd,
            "attention_type": (attention_override or model.attention_type).lower(),
            "nvme_offload": nvme_offload,
            "sla_itl_ms": sla_itl_ms,
        },
        "memory_gb": {
            "total_vram_gb": round(total_vram_gb, 2),
            "weight_vram_gb": round(weight_vram_gb, 2),
            "kv_cache_gb": round(kv_vram_gb, 2),
            "kv_per_token_kb": round(kv_per_tok_bytes / 1024.0, 3),
            "activation_overhead_gb": round(activation_overhead_gb, 2),
            "total_required_gb": round(total_required_gb, 2),
            "vram_spill_gb": round(vram_spill_gb, 2),
        },
        "performance": {
            "regime": regime,
            "prefill_ttft_ms": round(prefill_ttft_ms, 2),
            "decode_itl_ms": round(itl_ms, 2),
            "decode_compute_ms": round(decode_compute_ms, 2),
            "decode_bw_ms": round(decode_bw_ms, 2),
            "nvme_offload_penalty_ms": round(nvme_penalty_ms, 2),
            "per_user_tok_s": round(per_user_tok_s, 2),
            "aggregate_tok_s": round(aggregate_tok_s, 2),
            "arithmetic_intensity_flops_per_byte": round(arithmetic_intensity, 2),
            "meets_itl_sla": meets_sla,
        },
    }


def sweep_concurrency(
    concurrencies: Optional[Iterable[int]] = None,
    **kwargs,
) -> dict:
    """Sweep concurrency levels and identify SLA-breach vs KV-OOM transition."""
    levels: List[int] = list(concurrencies) if concurrencies else [1, 2, 4, 8, 16, 32, 64, 128]
    rows = []
    first_sla_breach = None
    first_kv_oom = None
    for c in levels:
        res = analyze_roofline(concurrency=c, **kwargs)
        perf = res["performance"]
        mem = res["memory_gb"]
        if first_sla_breach is None and not perf["meets_itl_sla"]:
            first_sla_breach = c
        if first_kv_oom is None and perf["regime"] in {"kv_capacity_oom", "weights_oom"}:
            first_kv_oom = c
        rows.append(
            {
                "concurrency": c,
                "regime": perf["regime"],
                "kv_cache_gb": mem["kv_cache_gb"],
                "decode_itl_ms": perf["decode_itl_ms"],
                "aggregate_tok_s": perf["aggregate_tok_s"],
                "meets_itl_sla": perf["meets_itl_sla"],
            }
        )

    if first_sla_breach is not None and (first_kv_oom is None or first_sla_breach < first_kv_oom):
        verdict = "Latency SLA breached before KV-cache OOM (compute/BW bound)"
    elif first_kv_oom is not None:
        verdict = "KV-cache / VRAM capacity exhausted first"
    else:
        verdict = "All tested concurrencies meet SLA within VRAM"

    return {
        "summary": {
            "first_sla_breach_concurrency": first_sla_breach,
            "first_kv_oom_concurrency": first_kv_oom,
            "bottleneck_verdict": verdict,
        },
        "sweep": rows,
    }
