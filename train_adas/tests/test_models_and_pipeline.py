"""Unit tests for Edge AI Architectures, Masked Multi-Task Loss, ONNX Export & Pi Adapter."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.pi_adas_adapter import PiADASModelAdapter  # noqa: E402
from export.onnx_exporter import export_to_onnx  # noqa: E402
from losses.multitask_loss import MultiTaskADASLoss  # noqa: E402
from models.architectures import build_model  # noqa: E402


class TestModelsLossAndAdapter(unittest.TestCase):
    def test_reparam_fusion_and_onnx_adapter_roundtrip(self):
        model = build_model("pirep_nano").eval()
        with tempfile.TemporaryDirectory() as tmp:
            onnx_p = Path(tmp) / "test_nano.onnx"
            info = export_to_onnx(model, onnx_p, input_hw=(240, 320))
            self.assertLess(info["reparam_fusion_max_abs_diff"], 1e-5)
            self.assertLess(info["onnx_ort_max_abs_diff"], 1e-5)
            self.assertEqual(info["onnx_mask_mismatch_pixels"], 0)
            # Ensure zero forbidden slow ARM operators
            for bad_op in ("PRelu", "ConvTranspose", "ScatterND", "Softmax"):
                self.assertNotIn(bad_op, info["op_counts"])

            # Verify Pi drop-in adapter contract on 640x480 camera frame
            adapter = PiADASModelAdapter(onnx_p, threads=2)
            dummy_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
            (boxes, road_bin, lane_bin), timing = adapter.predict(dummy_bgr, 0.25, 0.45)
            self.assertEqual(road_bin.shape, (480, 640))
            self.assertEqual(lane_bin.shape, (480, 640))
            self.assertEqual(road_bin.dtype, np.uint8)
            self.assertEqual(lane_bin.dtype, np.uint8)
            self.assertEqual(boxes.shape[1], 6)
            self.assertIn("inference_ms", timing)

    def test_masked_loss_ignores_missing_tasks(self):
        model = build_model("pirep_nano")
        criterion = MultiTaskADASLoss()
        x = torch.randn(2, 3, 240, 320)
        preds = model(x)
        batch = {
            "road_mask": torch.full((2, 240, 320), 255, dtype=torch.int64),
            "lane_mask": torch.zeros((2, 240, 320), dtype=torch.int64),
            "det_hm": torch.zeros((2, 4, 30, 40), dtype=torch.float32),
            "det_reg": torch.zeros((2, 4, 30, 40), dtype=torch.float32),
            "det_reg_mask": torch.zeros((2, 30, 40), dtype=torch.float32),
            # Sample 0 & 1 have ONLY lane_seg valid; road_seg and detection are missing!
            "task_valid": torch.tensor([[False, True, False], [False, True, False]], dtype=torch.bool),
        }
        losses = criterion(preds, batch)
        self.assertEqual(float(losses["road"].item()), 0.0)
        self.assertEqual(float(losses["det_hm"].item()), 0.0)
        self.assertEqual(float(losses["det_reg"].item()), 0.0)
        self.assertGreater(float(losses["lane"].item()), 0.0)


if __name__ == "__main__":
    unittest.main()
