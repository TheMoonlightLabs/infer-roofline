"""infer-roofline: Reproducible LLM inference roofline analyzer & benchmarker."""

from .models import GPUS, MODELS, GPUConfig, ModelConfig
from .roofline import analyze_roofline, kv_bytes_per_token, sweep_concurrency

__all__ = [
    "GPUS",
    "MODELS",
    "GPUConfig",
    "ModelConfig",
    "analyze_roofline",
    "kv_bytes_per_token",
    "sweep_concurrency",
]
__version__ = "0.1.0"
