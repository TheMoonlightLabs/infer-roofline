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
  "b200-192gb": {
    name: "NVIDIA B200 SXM6 192GB",
    vram_gb: 192.0,
    fp16_tflops: 2250.0,
    fp8_tflops: 4500.0,
    mem_bw_gb_s: 8000.0,
    nvme_bw_gb_s: 14.0,
  },
  "h200-141gb": {
    name: "NVIDIA H200 SXM5 141GB",
    vram_gb: 141.0,
    fp16_tflops: 989.0,
    fp8_tflops: 1979.0,
    mem_bw_gb_s: 4800.0,
    nvme_bw_gb_s: 7.0,
  },
  "mi300x-192gb": {
    name: "AMD Instinct MI300X 192GB",
    vram_gb: 192.0,
    fp16_tflops: 1307.0,
    fp8_tflops: 2614.0,
    mem_bw_gb_s: 5300.0,
    nvme_bw_gb_s: 7.0,
  },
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
    const recentWindow = Math.min(contextLen, 2048);
    const olderTokens = Math.max(0, contextLen - recentWindow);
    const totalBytes = recentWindow * model.layers * standardPerLayer + olderTokens * standardPerLayer;
    return contextLen > 0 ? totalBytes / contextLen : model.layers * standardPerLayer;
  }
  return model.layers * standardPerLayer;
}

const MAX_BODY_BYTES = 16384;

function parseFiniteNum(val, fallback, min, max, field) {
  if (val === undefined || val === null) return { ok: true, value: fallback };
  const n = typeof val === "number" ? val : typeof val === "string" && val.trim() !== "" ? Number(val) : NaN;
  if (!Number.isFinite(n)) return { ok: false, error: `Invalid numeric value for '${field}'` };
  return { ok: true, value: Math.max(min, Math.min(max, n)) };
}

async function readBoundedJson(request) {
  const cl = request.headers.get("content-length");
  if (cl !== null && Number(cl) > MAX_BODY_BYTES) {
    return { ok: false, status: 413, error: `Payload exceeds ${MAX_BODY_BYTES} bytes` };
  }
  if (!request.body) return { ok: true, data: {} };
  const reader = request.body.getReader();
  const chunks = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > MAX_BODY_BYTES) {
      try { await reader.cancel(); } catch {}
      return { ok: false, status: 413, error: `Payload exceeds ${MAX_BODY_BYTES} bytes` };
    }
    chunks.push(value);
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  const text = new TextDecoder().decode(merged);
  if (!text.trim()) return { ok: true, data: {} };
  try {
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { ok: false, status: 400, error: "JSON body must be an object" };
    }
    return { ok: true, data: parsed };
  } catch {
    return { ok: false, status: 400, error: "Invalid JSON body" };
  }
}

function analyzeRoofline(params) {
  const modelKey = String(params.model ?? "llama-3.1-70b").toLowerCase();
  const gpuKey = String(params.gpu ?? "h100-80gb").toLowerCase();
  if (!Object.hasOwn(MODELS, modelKey)) {
    return { error: `Unknown model '${modelKey}'. Valid: ${Object.keys(MODELS).join(", ")}` };
  }
  if (!Object.hasOwn(GPUS, gpuKey)) {
    return { error: `Unknown gpu '${gpuKey}'. Valid: ${Object.keys(GPUS).join(", ")}` };
  }
  const model = MODELS[modelKey];
  const gpu = GPUS[gpuKey];

  const ctxP = parseFiniteNum(params.context_len, 8192, 1, 1048576, "context_len");
  if (!ctxP.ok) return { error: ctxP.error };
  const concP = parseFiniteNum(params.concurrency, 1, 1, 4096, "concurrency");
  if (!concP.ok) return { error: concP.error };
  const slaP = parseFiniteNum(params.sla_itl_ms, 50.0, 1, 60000, "sla_itl_ms");
  if (!slaP.ok) return { error: slaP.error };
  const ngpuP = parseFiniteNum(params.num_gpus, 1, 1, 64, "num_gpus");
  if (!ngpuP.ok) return { error: ngpuP.error };

  const contextLen = Math.trunc(ctxP.value);
  const concurrency = Math.trunc(concP.value);
  const slaItlMs = slaP.value;
  const numGpus = Math.trunc(ngpuP.value);

  const weightDtype = String(params.weight_dtype ?? "fp8").toLowerCase();
  const kvDtype = String(params.kv_dtype ?? "fp8").toLowerCase();
  const attentionOverride = params.attention_type ? String(params.attention_type).toLowerCase() : null;
  const nvmeOffload = Boolean(params.nvme_offload ?? false);

  if (!Object.hasOwn(DTYPE_BYTES, weightDtype)) return { error: `Invalid weight_dtype '${weightDtype}'` };
  if (!Object.hasOwn(DTYPE_BYTES, kvDtype)) return { error: `Invalid kv_dtype '${kvDtype}'` };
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

  const prefillFlops = 2 * model.active_params_b * 1e9 * contextLen * concurrency;
  const prefillTimeMs = (prefillFlops / (effectiveTflops * 1e12)) * 1000;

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
        version: "0.3.1",
        status: "ok",
        repo: "https://github.com/TheMoonlightLabs/infer-roofline",
        endpoints: ["GET /v1/presets", "POST /v1/analyze", "POST /v1/sweep"],
      });
    }

    if (request.method === "GET" && path === "/v1/presets") {
      return json({ ok: true, models: MODELS, gpus: GPUS });
    }

    if (request.method === "POST" && (path === "/v1/analyze" || path === "/v1/sweep")) {
      const parsed = await readBoundedJson(request);
      if (!parsed.ok) {
        return json({ ok: false, error: parsed.error }, parsed.status);
      }
      const result = path === "/v1/analyze" ? analyzeRoofline(parsed.data) : sweepConcurrency(parsed.data);
      return json(result, result.error ? 400 : 200);
    }

    return json({ ok: false, error: "Not found" }, 404);
  },
};
