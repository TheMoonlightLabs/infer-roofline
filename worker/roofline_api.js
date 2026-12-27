// infer-roofline Cloudflare Worker API
// Deterministic LLM Inference Roofline & KV-Cache/NVMe Analyzer

const MODELS = {
  "llama-3.1-8b": {
    name: "Llama-3.1-8B",
    layers: 32,
    hidden_dim: 4096,
    num_heads: 32,
    num_kv_heads: 8,
    head_dim: 128,
    active_params_b: 8.03,
    total_params_b: 8.03,
    attention_type: "gqa",
    mla_kv_lora_rank: 0,
  },
  "llama-3.1-70b": {
    name: "Llama-3.1-70B",
    layers: 80,
    hidden_dim: 8192,
    num_heads: 64,
    num_kv_heads: 8,
    head_dim: 128,
    active_params_b: 70.6,
    total_params_b: 70.6,
    attention_type: "gqa",
    mla_kv_lora_rank: 0,
  },
  "qwen2.5-32b": {
    name: "Qwen2.5-32B",
    layers: 64,
    hidden_dim: 5120,
    num_heads: 40,
    num_kv_heads: 8,
    head_dim: 128,
    active_params_b: 32.5,
    total_params_b: 32.5,
    attention_type: "gqa",
    mla_kv_lora_rank: 0,
  },
  "deepseek-v3-mla": {
    name: "DeepSeek-V3 (MLA MoE)",
    layers: 61,
    hidden_dim: 7168,
    num_heads: 128,
    num_kv_heads: 128,
    head_dim: 128,
    active_params_b: 37.0,
    total_params_b: 671.0,
    attention_type: "mla",
    mla_kv_lora_rank: 576,
  },
  "mixtral-8x7b": {
    name: "Mixtral-8x7B-MoE",
    layers: 32,
    hidden_dim: 4096,
    num_heads: 32,
    num_kv_heads: 8,
    head_dim: 128,
    active_params_b: 12.9,
    total_params_b: 46.7,
    attention_type: "gqa",
    mla_kv_lora_rank: 0,
  },
};

const GPUS = {
  "h100-80gb": {
    name: "NVIDIA H100 SXM5 80GB",
    vram_gb: 80.0,
    fp16_tflops: 989.0,
    fp8_tflops: 1979.0,
    mem_bw_gb_s: 3350.0,
    nvme_bw_gb_s: 7.0,
  },
  "a100-80gb": {
    name: "NVIDIA A100 SXM4 80GB",
    vram_gb: 80.0,
    fp16_tflops: 312.0,
    fp8_tflops: 312.0,
    mem_bw_gb_s: 2039.0,
    nvme_bw_gb_s: 7.0,
  },
  "l40s-48gb": {
    name: "NVIDIA L40S 48GB",
    vram_gb: 48.0,
    fp16_tflops: 362.0,
    fp8_tflops: 733.0,
    mem_bw_gb_s: 864.0,
    nvme_bw_gb_s: 6.5,
  },
  "rtx-4090-24gb": {
    name: "NVIDIA RTX 4090 24GB",
    vram_gb: 24.0,
    fp16_tflops: 165.2,
    fp8_tflops: 330.3,
    mem_bw_gb_s: 1008.0,
    nvme_bw_gb_s: 6.0,
  },
  "tesla-p100-16gb": {
    name: "NVIDIA Tesla P100 16GB",
    vram_gb: 16.0,
    fp16_tflops: 21.2,
    fp8_tflops: 21.2,
    mem_bw_gb_s: 732.0,
    nvme_bw_gb_s: 3.5,
  },
};

const DTYPE_BYTES = { fp16: 2.0, bf16: 2.0, fp8: 1.0, int8: 1.0, int4: 0.5 };
const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};

function json(data, status = 200) {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...CORS_HEADERS },
  });
}

function kvBytesPerToken(model, kvDtype, attentionOverride = null, contextLen = 4096) {
  const b = DTYPE_BYTES[kvDtype];
  const attn = attentionOverride || model.attention_type;
  if (attn === "mla" && model.mla_kv_lora_rank > 0) {
    return model.layers * model.mla_kv_lora_rank * b;
  }
  const standardPerLayer = 2 * model.num_kv_heads * model.head_dim * b;
  if (attn === "lastkv") {
    // LastKV (Cai et al.): recent 2 chunks (e.g. 2048 tokens) full KV, older tokens share last layer KV
    const recentWindow = Math.min(contextLen, 2048);
    const olderTokens = Math.max(0, contextLen - recentWindow);
    const totalBytes = recentWindow * model.layers * standardPerLayer + olderTokens * standardPerLayer;
    return contextLen > 0 ? totalBytes / contextLen : model.layers * standardPerLayer;
  }
  return model.layers * standardPerLayer;
}

function analyzeRoofline(params) {
  const modelKey = String(params.model || "llama-3.1-70b").toLowerCase();
  const gpuKey = String(params.gpu || "h100-80gb").toLowerCase();
  const model = MODELS[modelKey];
  const gpu = GPUS[gpuKey];
  if (!model) return { error: `Unknown model '${modelKey}'. Valid: ${Object.keys(MODELS).join(", ")}` };
  if (!gpu) return { error: `Unknown gpu '${gpuKey}'. Valid: ${Object.keys(GPUS).join(", ")}` };

  const contextLen = Math.max(1, Math.min(1048576, Number(params.context_len ?? 8192)));
  const concurrency = Math.max(1, Math.min(4096, Number(params.concurrency ?? 1)));
  const weightDtype = String(params.weight_dtype || "fp8").toLowerCase();
  const kvDtype = String(params.kv_dtype || "fp8").toLowerCase();
  const attentionOverride = params.attention_type ? String(params.attention_type).toLowerCase() : null;
  const nvmeOffload = Boolean(params.nvme_offload ?? false);
  const slaItlMs = Math.max(1, Number(params.sla_itl_ms ?? 50.0));
  const numGpus = Math.max(1, Math.min(64, Number(params.num_gpus ?? 1)));

  if (!DTYPE_BYTES[weightDtype]) return { error: `Invalid weight_dtype '${weightDtype}'` };
  if (!DTYPE_BYTES[kvDtype]) return { error: `Invalid kv_dtype '${kvDtype}'` };
  if (attentionOverride && !["mha", "gqa", "mla", "lastkv"].includes(attentionOverride)) {
    return { error: `Invalid attention_type '${attentionOverride}'` };
  }

  const totalVramGb = gpu.vram_gb * numGpus;
  const weightVramGb = (model.total_params_b * 1e9 * DTYPE_BYTES[weightDtype]) / 1e9;
  const kvPerTokBytes = kvBytesPerToken(model, kvDtype, attentionOverride, contextLen);
  const kvVramGb = (kvPerTokBytes * contextLen * concurrency) / 1e9;
  const activationOverheadGb = 0.08 * weightVramGb + 0.5 * numGpus;
  const totalRequiredGb = weightVramGb + kvVramGb + activationOverheadGb;
  const vramSpillGb = Math.max(0, totalRequiredGb - totalVramGb);

  const effectiveTflops = (weightDtype === "fp8" || weightDtype === "int8" ? gpu.fp8_tflops : gpu.fp16_tflops) * numGpus * 0.65;
  const effectiveBwGbS = gpu.mem_bw_gb_s * numGpus * 0.80;

  // Prefill (compute-heavy): ~2 * active_params * context_len * concurrency FLOPs
  const prefillFlops = 2 * model.active_params_b * 1e9 * contextLen * concurrency;
  const prefillTimeMs = (prefillFlops / (effectiveTflops * 1e12)) * 1000;

  // Decode step (1 token per concurrent sequence):
  const decodeFlops = 2 * model.active_params_b * 1e9 * concurrency;
  const decodeComputeMs = (decodeFlops / (effectiveTflops * 1e12)) * 1000;
  const activeWeightBytes = model.active_params_b * 1e9 * DTYPE_BYTES[weightDtype];
  const decodeBytesReadGb = (activeWeightBytes / 1e9) + kvVramGb;
  const decodeBwMs = (decodeBytesReadGb / effectiveBwGbS) * 1000;

  let nvmePenaltyMs = 0;
  if (vramSpillGb > 0 && nvmeOffload) {
    nvmePenaltyMs = (vramSpillGb / gpu.nvme_bw_gb_s) * 1000;
  }

  const itlMs = Math.max(decodeComputeMs, decodeBwMs) + nvmePenaltyMs;
  const aggregateTokS = itlMs > 0 ? (concurrency * 1000) / itlMs : 0;
  const perUserTokS = itlMs > 0 ? 1000 / itlMs : 0;
  const arithmeticIntensity = decodeBytesReadGb > 0 ? decodeFlops / (decodeBytesReadGb * 1e9) : 0;

  let regime = "memory_bw_bound";
  if (weightVramGb + activationOverheadGb > totalVramGb) {
    regime = "weights_oom";
  } else if (vramSpillGb > 0 && !nvmeOffload) {
    regime = "kv_capacity_oom";
  } else if (nvmePenaltyMs > Math.max(decodeComputeMs, decodeBwMs)) {
    regime = "nvme_offload_bound";
  } else if (decodeComputeMs >= decodeBwMs) {
    regime = "compute_bound";
  }

  return {
    ok: true,
    config: {
      model: modelKey,
      gpu: gpuKey,
      num_gpus: numGpus,
      context_len: contextLen,
      concurrency,
      weight_dtype: weightDtype,
      kv_dtype: kvDtype,
      attention_type: attentionOverride || model.attention_type,
      nvme_offload: nvmeOffload,
      sla_itl_ms: slaItlMs,
    },
    memory_gb: {
      total_vram_gb: round(totalVramGb),
      weight_vram_gb: round(weightVramGb),
      kv_cache_gb: round(kvVramGb),
      kv_per_token_kb: round(kvPerTokBytes / 1024, 3),
      activation_overhead_gb: round(activationOverheadGb),
      total_required_gb: round(totalRequiredGb),
      vram_spill_gb: round(vramSpillGb),
    },
    performance: {
      regime,
      prefill_ttft_ms: round(prefillTimeMs),
      decode_itl_ms: round(itlMs),
      decode_compute_ms: round(decodeComputeMs),
      decode_bw_ms: round(decodeBwMs),
      nvme_offload_penalty_ms: round(nvmePenaltyMs),
      per_user_tok_s: round(perUserTokS),
      aggregate_tok_s: round(aggregateTokS),
      arithmetic_intensity_flops_per_byte: round(arithmeticIntensity),
      meets_itl_sla: regime !== "weights_oom" && regime !== "kv_capacity_oom" && itlMs <= slaItlMs,
    },
  };
}

function sweepConcurrency(params) {
  const levels = Array.isArray(params.concurrencies) && params.concurrencies.length > 0
    ? params.concurrencies.slice(0, 32).map(Number)
    : [1, 2, 4, 8, 16, 32, 64, 128];
  const rows = [];
  let firstSlaBreach = null;
  let firstKvOom = null;
  for (const c of levels) {
    const res = analyzeRoofline({ ...params, concurrency: c });
    if (res.error) return res;
    if (firstSlaBreach === null && !res.performance.meets_itl_sla) firstSlaBreach = c;
    if (firstKvOom === null && (res.performance.regime === "kv_capacity_oom" || res.performance.regime === "weights_oom")) {
      firstKvOom = c;
    }
    rows.push({
      concurrency: c,
      regime: res.performance.regime,
      kv_cache_gb: res.memory_gb.kv_cache_gb,
      decode_itl_ms: res.performance.decode_itl_ms,
      aggregate_tok_s: res.performance.aggregate_tok_s,
      meets_itl_sla: res.performance.meets_itl_sla,
    });
  }
  return {
    ok: true,
    summary: {
      first_sla_breach_concurrency: firstSlaBreach,
      first_kv_oom_concurrency: firstKvOom,
      bottleneck_verdict:
        firstSlaBreach !== null && (firstKvOom === null || firstSlaBreach < firstKvOom)
          ? "Latency SLA breached before KV-cache OOM (compute/BW bound)"
          : firstKvOom !== null
          ? "KV-cache / VRAM capacity exhausted first"
          : "All tested concurrencies meet SLA within VRAM",
    },
    sweep: rows,
  };
}

function round(n, digits = 2) {
  const f = Math.pow(10, digits);
  return Math.round(n * f) / f;
}

export default {
  async fetch(request) {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }
    const url = new URL(request.url);
    const path = url.pathname;

    if (request.method === "GET" && (path === "/" || path === "/health")) {
      return json({
        service: "infer-roofline-api",
        version: "0.1.0",
        status: "ok",
        repo: "https://github.com/TheMoonlightLabs/infer-roofline",
        endpoints: ["GET /v1/presets", "POST /v1/analyze", "POST /v1/sweep"],
      });
    }

    if (request.method === "GET" && path === "/v1/presets") {
      return json({ ok: true, models: MODELS, gpus: GPUS });
    }

    if (request.method === "POST" && (path === "/v1/analyze" || path === "/v1/sweep")) {
      let body;
      try {
        body = await request.json();
      } catch {
        return json({ ok: false, error: "Invalid JSON body" }, 400);
      }
      const result = path === "/v1/analyze" ? analyzeRoofline(body || {}) : sweepConcurrency(body || {});
      return json(result, result.error ? 400 : 200);
    }

    return json({ ok: false, error: "Not found" }, 404);
  },
};
