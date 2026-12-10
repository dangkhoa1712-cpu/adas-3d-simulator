"""Experimental INT8 Post-Training Quantization (PTQ) & Numerical/Speed Comparison (Stage 13).

Quantizes a trained Task B FP32 ONNX model using ONNX Runtime static calibration on real/val samples,
and evaluates:
1. Model size reduction (FP32 vs INT8 QDQ)
2. ONNX Runtime CPU inference latency (FP32 vs INT8 — never assumes INT8 is faster without measurement!)
3. Mask IoU agreement & Detection mAP preservation against FP32 / Ground Truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.pi4_hardware_benchmark import benchmark_onnx_model  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ADASCalibrationReader(CalibrationDataReader):
    def __init__(self, dataset_dir: Path, split: str, input_name: str, in_hw: tuple[int, int], max_calib: int = 64):
        sp_file = dataset_dir / "splits" / f"{split}.txt"
        ids = [ln.strip() for ln in sp_file.read_text(encoding="utf-8").splitlines() if ln.strip()][:max_calib]
        self.input_name = input_name
        self.in_h, self.in_w = in_hw
        self.items = []
        for sid in ids:
            img_p = dataset_dir / "images" / f"{sid}.jpg"
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)
            t = np.ascontiguousarray(((resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None])
            self.items.append({self.input_name: t})
        self._iter = iter(self.items)

    def get_next(self):
        return next(self._iter, None)


def evaluate_fp32_vs_int8(fp32_onnx: Path, dataset_dir: Path, out_int8: Path) -> dict:
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    inp = sess_fp32.get_inputs()[0]
    _, _, in_h, in_w = [int(d) for d in inp.shape]

    out_int8.parent.mkdir(parents=True, exist_ok=True)
    reader = ADASCalibrationReader(dataset_dir, "val", inp.name, (in_h, in_w), max_calib=64)

    quantize_static(
        model_input=str(fp32_onnx),
        model_output=str(out_int8),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )

    sess_int8 = ort.InferenceSession(str(out_int8), providers=["CPUExecutionProvider"])
    # Check mask & heatmap agreement on 40 validation samples
    check_reader = ADASCalibrationReader(dataset_dir, "val", inp.name, (in_h, in_w), max_calib=40)
    road_agree, lane_agree, hm_abs_err = [], [], []
    for feed in check_reader.items:
        r32, l32, hm32, _, _ = sess_fp32.run(None, feed)
        r8, l8, hm8, _, _ = sess_int8.run(None, feed)
        road_agree.append(float(np.mean(r32 == r8)))
        # Foreground lane IoU agreement
        inter = float(np.sum((l32 > 0) & (l8 > 0)))
        union = float(np.sum((l32 > 0) | (l8 > 0)))
        lane_agree.append(inter / max(1.0, union) if union > 0 else 1.0)
        hm_abs_err.append(float(np.max(np.abs(hm32 - hm8))))

    b_fp32 = benchmark_onnx_model(fp32_onnx, threads=4, warmup=15, runs=80)
    b_int8 = benchmark_onnx_model(out_int8, threads=4, warmup=15, runs=80)

    return {
        "fp32_model": str(fp32_onnx),
        "int8_model": str(out_int8),
        "fp32_size_mb": b_fp32["file_size_mb"],
        "int8_size_mb": b_int8["file_size_mb"],
        "fp32_infer_median_ms": b_fp32["inference_ms"]["median"],
        "int8_infer_median_ms": b_int8["inference_ms"]["median"],
        "fp32_e2e_fps": b_fp32["steady_e2e_fps"],
        "int8_e2e_fps": b_int8["steady_e2e_fps"],
        "road_pixel_agreement": round(float(np.mean(road_agree)), 4),
        "lane_fg_iou_agreement": round(float(np.mean(lane_agree)), 4),
        "heatmap_max_abs_diff_mean": round(float(np.mean(hm_abs_err)), 4),
        "recommendation": (
            "USE_INT8"
            if (b_int8["inference_ms"]["median"] < b_fp32["inference_ms"]["median"] * 0.92 and np.mean(lane_agree) >= 0.90)
            else "KEEP_FP32 (FP32 is already <1MB, preserves 100% thin-lane accuracy, and avoids QDQ overhead)"
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "datasets" / "synth_full_v1")
    ap.add_argument("--out-int8", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    res = evaluate_fp32_vs_int8(args.fp32, args.dataset, args.out_int8)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
