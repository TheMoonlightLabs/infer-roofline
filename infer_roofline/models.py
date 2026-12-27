"""Frontier LLM architecture and GPU hardware presets."""

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class ModelConfig:
    name: str
    layers: int
    hidden_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    active_params_b: float
    total_params_b: float
    attention_type: str  # "mha" | "gqa" | "mla" | "lastkv"
    mla_kv_lora_rank: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GPUConfig:
    name: str
    vram_gb: float
    fp16_tflops: float
    fp8_tflops: float
    mem_bw_gb_s: float
    nvme_bw_gb_s: float

    def to_dict(self) -> dict:
        return asdict(self)


MODELS: Dict[str, ModelConfig] = {
    "llama-3.1-8b": ModelConfig(
        name="Llama-3.1-8B",
        layers=32,
        hidden_dim=4096,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        active_params_b=8.03,
        total_params_b=8.03,
        attention_type="gqa",
    ),
    "llama-3.1-70b": ModelConfig(
        name="Llama-3.1-70B",
        layers=80,
        hidden_dim=8192,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        active_params_b=70.6,
        total_params_b=70.6,
        attention_type="gqa",
    ),
    "qwen2.5-32b": ModelConfig(
        name="Qwen2.5-32B",
        layers=64,
        hidden_dim=5120,
        num_heads=40,
        num_kv_heads=8,
        head_dim=128,
        active_params_b=32.5,
        total_params_b=32.5,
        attention_type="gqa",
    ),
    "deepseek-v3-mla": ModelConfig(
        name="DeepSeek-V3 (MLA MoE)",
        layers=61,
        hidden_dim=7168,
        num_heads=128,
        num_kv_heads=128,
        head_dim=128,
        active_params_b=37.0,
        total_params_b=671.0,
        attention_type="mla",
        mla_kv_lora_rank=576,
    ),
    "mixtral-8x7b": ModelConfig(
        name="Mixtral-8x7B-MoE",
        layers=32,
        hidden_dim=4096,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        active_params_b=12.9,
        total_params_b=46.7,
        attention_type="gqa",
    ),
}

GPUS: Dict[str, GPUConfig] = {
    "b200-192gb": GPUConfig(
        name="NVIDIA B200 SXM6 192GB",
        vram_gb=192.0,
        fp16_tflops=2250.0,
        fp8_tflops=4500.0,
        mem_bw_gb_s=8000.0,
        nvme_bw_gb_s=14.0,
    ),
    "h200-141gb": GPUConfig(
        name="NVIDIA H200 SXM5 141GB",
        vram_gb=141.0,
        fp16_tflops=989.0,
        fp8_tflops=1979.0,
        mem_bw_gb_s=4800.0,
        nvme_bw_gb_s=7.0,
    ),
    "mi300x-192gb": GPUConfig(
        name="AMD Instinct MI300X 192GB",
        vram_gb=192.0,
        fp16_tflops=1307.0,
        fp8_tflops=2614.0,
        mem_bw_gb_s=5300.0,
        nvme_bw_gb_s=7.0,
    ),
    "h100-80gb": GPUConfig(
        name="NVIDIA H100 SXM5 80GB",
        vram_gb=80.0,
        fp16_tflops=989.0,
        fp8_tflops=1979.0,
        mem_bw_gb_s=3350.0,
        nvme_bw_gb_s=7.0,
    ),
    "a100-80gb": GPUConfig(
        name="NVIDIA A100 SXM4 80GB",
        vram_gb=80.0,
        fp16_tflops=312.0,
        fp8_tflops=312.0,
        mem_bw_gb_s=2039.0,
        nvme_bw_gb_s=7.0,
    ),
    "l40s-48gb": GPUConfig(
        name="NVIDIA L40S 48GB",
        vram_gb=48.0,
        fp16_tflops=362.0,
        fp8_tflops=733.0,
        mem_bw_gb_s=864.0,
        nvme_bw_gb_s=6.5,
    ),
    "rtx-4090-24gb": GPUConfig(
        name="NVIDIA RTX 4090 24GB",
        vram_gb=24.0,
        fp16_tflops=165.2,
        fp8_tflops=330.3,
        mem_bw_gb_s=1008.0,
        nvme_bw_gb_s=6.0,
    ),
    "tesla-p100-16gb": GPUConfig(
        name="NVIDIA Tesla P100 16GB",
        vram_gb=16.0,
        fp16_tflops=21.2,
        fp8_tflops=21.2,
        mem_bw_gb_s=732.0,
        nvme_bw_gb_s=3.5,
    ),
}
