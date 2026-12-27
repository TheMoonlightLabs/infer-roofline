"""Unit tests for infer_roofline analytical engine and CLI."""

import json
import subprocess
import sys
import unittest

from infer_roofline.models import MODELS
from infer_roofline.roofline import analyze_roofline, kv_bytes_per_token, sweep_concurrency


class TestRooflineEngine(unittest.TestCase):
    def test_lastkv_reduces_kv_cache_dramatically_at_128k(self):
        model = MODELS["llama-3.1-70b"]
        gqa_bytes = kv_bytes_per_token(model, kv_dtype="fp16", attention_override="gqa", context_len=131072)
        lastkv_bytes = kv_bytes_per_token(model, kv_dtype="fp16", attention_override="lastkv", context_len=131072)
        ratio = gqa_bytes / lastkv_bytes
        self.assertGreater(ratio, 30.0)

    def test_mla_vs_gqa_deepseek(self):
        model = MODELS["deepseek-v3-mla"]
        mla_bytes = kv_bytes_per_token(model, kv_dtype="fp8", attention_override="mla")
        mha_bytes = kv_bytes_per_token(model, kv_dtype="fp8", attention_override="mha")
        self.assertLess(mla_bytes, mha_bytes * 0.05)

    def test_nvme_offload_penalty_applies_on_spill(self):
        no_offload = analyze_roofline(
            model_key="llama-3.1-70b",
            gpu_key="h100-80gb",
            context_len=32768,
            concurrency=16,
            weight_dtype="fp8",
            kv_dtype="fp8",
            nvme_offload=False,
        )
        self.assertEqual(no_offload["performance"]["regime"], "kv_capacity_oom")
        self.assertEqual(no_offload["performance"]["nvme_offload_penalty_ms"], 0.0)

        with_offload = analyze_roofline(
            model_key="llama-3.1-70b",
            gpu_key="h100-80gb",
            context_len=32768,
            concurrency=16,
            weight_dtype="fp8",
            kv_dtype="fp8",
            nvme_offload=True,
        )
        self.assertEqual(with_offload["performance"]["regime"], "nvme_offload_bound")
        self.assertGreater(with_offload["performance"]["nvme_offload_penalty_ms"], 100.0)

    def test_sweep_identifies_sla_vs_oom(self):
        res = sweep_concurrency(
            concurrencies=[1, 4, 16, 64],
            model_key="llama-3.1-8b",
            gpu_key="h100-80gb",
            context_len=8192,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sla_itl_ms=20.0,
        )
        self.assertEqual(len(res["sweep"]), 4)
        self.assertIn("bottleneck_verdict", res["summary"])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            analyze_roofline(model_key="nonexistent")
        with self.assertRaises(ValueError):
            analyze_roofline(gpu_key="nonexistent")
        with self.assertRaises(ValueError):
            analyze_roofline(context_len=0)

    def test_cli_analyze_and_sweep_json(self):
        proc = subprocess.run(
            [sys.executable, "-m", "infer_roofline", "analyze", "--model", "llama-3.1-8b", "--gpu", "h100-80gb"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["config"]["model"], "llama-3.1-8b")
        self.assertIn("decode_itl_ms", data["performance"])

        proc2 = subprocess.run(
            [sys.executable, "-m", "infer_roofline", "sweep", "--model", "llama-3.1-70b", "--gpu", "h100-80gb", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data2 = json.loads(proc2.stdout)
        self.assertIn("summary", data2)
        self.assertEqual(len(data2["sweep"]), 8)


if __name__ == "__main__":
    unittest.main()
