import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang_audit import inspect_source, model_info, package_root


class AuditTest(unittest.TestCase):
    def test_nested_quantization(self):
        with tempfile.TemporaryDirectory() as tmp:
            quant = {"quant_method": "compressed-tensors", "config_groups": {
                "group0": {"weights": {"num_bits": 4, "group_size": 128}}}}
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"text_config": {
                "hc_count": 4, "quantization_config": quant}}))
            result = model_info(path.parent)
            self.assertEqual(result["hc_count"], 4)
            self.assertEqual(result["quantization"]["group0"]["group_size"], 128)

    def test_source_is_never_executed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "python/sglang"
            models = package / "srt/models"
            models.mkdir(parents=True)
            (models / "qwen4_exp.py").write_text(
                "raise AssertionError()\ndef _use_qwen4_varlen_prefill():\n"
                "    if not is_cuda(): return False\n")
            tuner = root / "benchmark/kernels/fused_moe_triton/common_utils.py"
            tuner.parent.mkdir(parents=True)
            tuner.write_text("def get_rocm_configs_compute_bound():\n"
                             "    for block_m in [32, 64]: pass\n")
            tables = root / "configs/triton_3_5_0"
            tables.mkdir(parents=True)
            for name in ("GPU_A", "GPU_AB"):
                (tables / f"E=256,N=256,device_name={name},dtype=int4_w4a16.json").touch()
            with patch.dict("os.environ", SGLANG_MOE_CONFIG_DIR=tmp):
                audit = inspect_source(package_root(root), "GPU A")
            self.assertEqual(audit["rocm_tuner_block_m"], [32, 64])
            self.assertEqual(audit["ple_varlen_first_if"], "not is_cuda()")
            self.assertEqual(len(audit["device_tables"]), 1)
            self.assertEqual(audit["int4_w4a16_tables"], 2)
