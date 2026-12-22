"""Model-free tests for device validation and timing (needs torch; no GPU, no downloads).

Run with the inference environment:
    .venv/bin/python -m unittest discover -s tests -v
Skipped automatically when torch/xgrammar are not installed.
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
    from scd_bench import inference as inf
    from scd_bench.models import MODELS
except ImportError:  # pragma: no cover
    inf = None


@unittest.skipIf(inf is None, "torch/transformers/xgrammar not installed")
class DeviceCheckTest(unittest.TestCase):
    def test_device_string(self):
        self.assertEqual(inf.device_string("cpu", 3), "cpu")
        self.assertEqual(inf.device_string("cuda", 1), "cuda:1")
        with self.assertRaises(inf.DeviceError):
            inf.device_string("cuda", -1)

    def test_cuda_unavailable_fails_clearly(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(inf.DeviceError, "not falling back to CPU"):
                inf.check_device("cuda:0", "float32")

    def test_load_engine_validates_before_download(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
             mock.patch.object(inf, "download_model") as download:
            with self.assertRaises(inf.DeviceError):
                inf.load_engine(MODELS["smollm2-1.7b"], "cuda:0", "bfloat16")
            download.assert_not_called()

    def test_gpu_index_out_of_range(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "device_count", return_value=1):
            with self.assertRaisesRegex(inf.DeviceError, "GPU index 2"):
                inf.check_device("cuda:2", "float32")

    def test_bfloat16_unsupported(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "device_count", return_value=1), \
             mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False), \
             mock.patch.object(torch.cuda, "get_device_name", return_value="Old GPU"):
            with self.assertRaisesRegex(inf.DeviceError, "no native bfloat16"):
                inf.check_device("cuda:0", "bfloat16")

    def test_unknown_dtype(self):
        with self.assertRaises(inf.DeviceError):
            inf.check_device("cpu", "int8")

    def test_cpu_dtypes_and_xgrammar_mask_pass(self):
        for dtype in ("float32", "bfloat16"):
            self.assertEqual(inf.check_device("cpu", dtype)["dtype"], dtype)

    def test_engine_synchronizes_only_on_cuda(self):
        with mock.patch.object(torch.cuda, "synchronize") as sync:
            fake = types.SimpleNamespace(device="cpu", device_type="cpu")
            inf.Engine.synchronize(fake)
            sync.assert_not_called()
            fake.device, fake.device_type = "cuda:1", "cuda"
            inf.Engine.synchronize(fake)
            sync.assert_called_once_with("cuda:1")


@unittest.skipIf(inf is None, "torch/transformers/xgrammar not installed")
class GenerationTimingTest(unittest.TestCase):
    def test_synchronize_brackets_generate(self):
        events = []

        def fake_generate(input_ids, **kwargs):
            events.append("generate")
            return torch.cat([input_ids, torch.tensor([[5, 6, 2]])], dim=1)

        engine = types.SimpleNamespace(
            device="cpu", eos_ids=[2], synchronize=lambda: events.append("sync"),
            model=types.SimpleNamespace(generate=fake_generate),
            tokenizer=types.SimpleNamespace(decode=lambda ids, skip_special_tokens: " ".join(map(str, ids))))
        out = inf.generate_one(engine, [1, 1], types.SimpleNamespace(max_new_tokens=256), None)
        self.assertEqual(events, ["sync", "generate", "sync"])
        self.assertEqual((out["stop_reason"], out["completion"], out["generated_tokens"]), ("eos", "5 6", 3))


@unittest.skipIf(inf is None, "torch/transformers/xgrammar not installed")
class PerformanceProfileTest(unittest.TestCase):
    def test_cpu_profile_fields(self):
        engine = types.SimpleNamespace(device="cpu", device_type="cpu",
                                       model=types.SimpleNamespace(config=types.SimpleNamespace(
                                           _attn_implementation="sdpa")))
        profile = inf.performance_profile(engine)
        for key in ("device_type", "cpu_model", "torch_threads", "torch_interop_threads",
                    "omp_num_threads", "float32_matmul_precision", "attn_implementation",
                    "xgrammar_mask_backend"):
            self.assertIn(key, profile)
        self.assertEqual(profile["torch_threads"], torch.get_num_threads())
        self.assertNotIn("gpu_name", profile)


if __name__ == "__main__":
    unittest.main()
