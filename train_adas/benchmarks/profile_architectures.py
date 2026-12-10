"""Architecture Profiler & ONNX Runtime CPU Latency Benchmark vs TriLiteNet & YOLOP (Stage 8 & 9).

Measures:
- Trainable vs Deploy-fused Parameters
- MACs (Multiply-Accumulate operations) & Peak Feature Activation Memory (MB)
- ONNX Graph Operator breakdown (confirming 0 PRelu, 0 ConvTranspose, 0 ScatterND, 0 Softmax)
- Actual ONNX Runtime CPU Latency (1-thread & 4-thread ARM Pi 4 thread simulation) + End-to-End Postprocess
  side-by-side against the actual `trilitenet-tiny-256-fp32.onnx` and `yolop-320-320.onnx` in workspace!
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from export.onnx_exporter import decode_center_detections, export_to_onnx  # noqa: E402
from models.architectures import build_model  # noqa: E402


def profile_pytorch_macs_and_mem(model: nn.Module, input_hw: tuple[int, int]) -> dict:
    """Compute exact Conv/Linear MACs and peak single-frame activation memory via forward hooks."""
    m = model.cpu().eval()
    total_macs = 0
    act_bytes_list = []

    def hook_fn(mod, inp, out):
        nonlocal total_macs
        if isinstance(out, torch.Tensor):
            act_bytes_list.append(out.numel() * 4)
        if isinstance(mod, nn.Conv2d):
            _, _, oh, ow = out.shape
            k_ops = (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
            total_macs += k_ops * mod.out_channels * oh * ow
        elif isinstance(mod, nn.Linear):
            total_macs += mod.in_features * mod.out_features

    hooks = [mod.register_forward_hook(hook_fn) for mod in m.modules()]
    x = torch.zeros(1, 3, input_hw[0], input_hw[1])
    with torch.no_grad():
        m(x)
    for h in hooks:
        h.remove()

    return {
        "macs_millions": round(total_macs / 1e6, 2),
        "gflops": round((total_macs * 2) / 1e9, 3),
        "total_activation_mb": round(sum(act_bytes_list) / (1024 * 1024), 2),
        "peak_single_tensor_mb": round(max(act_bytes_list) / (1024 * 1024), 3) if act_bytes_list else 0.0,
    }


def bench_ort_session(
    onnx_source: Path | bytes,
    threads: int = 4,
    warmup: int = 15,
    runs: int = 80,
    postproc_kind: str = "ours",
) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(
        onnx_source if isinstance(onnx_source, bytes) else str(onnx_source),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
    _, _, h, w = shape
    rng = np.random.default_rng(123)
    dummy_frame = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)

    def run_once():
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(dummy_frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        tensor = (resized.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
        t1 = time.perf_counter()
        outs = sess.run(None, {inp.name: tensor})
        t2 = time.perf_counter()
        if postproc_kind == "ours":
            road_id, lane_id, hm_prob, hm_max, reg = outs
            road_m = cv2.resize(road_id[0], (640, 480), interpolation=cv2.INTER_NEAREST)
            lane_m = cv2.resize(lane_id[0], (640, 480), interpolation=cv2.INTER_NEAREST)
            boxes = decode_center_detections(hm_prob, hm_max, reg, conf_thresh=0.30, img_w=w, img_h=h)
            _ = (road_m, lane_m, boxes)
        else:
            det, road, lane = outs
            road_m = cv2.resize(road[0].argmax(axis=0).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
            lane_m = cv2.resize(lane[0].argmax(axis=0).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
            rows = det[0]
            scores = rows[:, 4] * rows[:, 5]
            _ = rows[scores > 0.30]
            _ = (road_m, lane_m)
        t3 = time.perf_counter()
        return (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000

    for _ in range(warmup):
        run_once()

    pre_l, inf_l, post_l = [], [], []
    for _ in range(runs):
        a, b, c = run_once()
        pre_l.append(a)
        inf_l.append(b)
        post_l.append(c)

    tot = np.array(pre_l) + np.array(inf_l) + np.array(post_l)
    return {
        "threads": threads,
        "input_hw": [h, w],
        "preprocess_ms": round(float(np.median(pre_l)), 3),
        "inference_ms": round(float(np.median(inf_l)), 3),
        "postprocess_ms": round(float(np.median(post_l)), 3),
        "e2e_median_ms": round(float(np.median(tot)), 3),
        "e2e_fps": round(1000.0 / max(1e-3, float(np.median(tot))), 1),
        "infer_only_fps": round(1000.0 / max(1e-3, float(np.median(inf_l))), 1),
    }


def main():
    out_dir = PROJECT_ROOT / "checkpoints" / "arch_probe_onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"note": "Measured on Windows 11 Laptop CPU (ORT Sequential) under identical conditions against real TriLiteNet-Tiny-256 & YOLOP-320 ONNX.", "candidates": []}

    # 1. Baseline TriLiteNet-Tiny-256 from workspace archive
    tar_p = PROJECT_ROOT.parent / "TEST_TINY256" / "Tiny256_test.tar.gz"
    if tar_p.exists():
        with tarfile.open(tar_p, "r:gz") as tf:
            tri_bytes = tf.extractfile("tiny256/fallback/weights/trilitenet-tiny-256-fp32.onnx").read()
        m_tri = onnx.load_from_string(tri_bytes)
        tri_ops = dict(Counter(n.op_type for n in m_tri.graph.node).most_common())
        results["candidates"].append({
            "name": "TriLiteNet-Tiny-256 (Baseline Archive)",
            "params": int(sum(np.prod(t.dims) for t in m_tri.graph.initializer)),
            "file_size_mb": round(len(tri_bytes) / (1024 * 1024), 3),
            "op_counts": tri_ops,
            "bench_4t": bench_ort_session(tri_bytes, threads=4, postproc_kind="yolop"),
            "bench_1t": bench_ort_session(tri_bytes, threads=1, postproc_kind="yolop"),
        })

    # 2. Baseline YOLOP-320 from workspace
    yolop_p = PROJECT_ROOT.parent / "YOLOP" / "weights" / "yolop-320-320.onnx"
    if yolop_p.exists():
        results["candidates"].append({
            "name": "YOLOP-320 (Reference)",
            "file_size_mb": round(yolop_p.stat().st_size / (1024 * 1024), 3),
            "bench_4t": bench_ort_session(yolop_p, threads=4, runs=25, postproc_kind="yolop"),
        })

    # 3. Our Edge AI Candidates
    specs = [
        ("pirep_nano_256x192", "pirep_nano", (192, 256), False),
        ("pirep_nano_320x240", "pirep_nano", (240, 320), False),
        ("pirep_small_320x240", "pirep_small", (240, 320), False),
        ("mobilev3_small_320x240", "mobilev3_small", (240, 320), False),
    ]
    for tag, arch, hw, pre in specs:
        kw = {"pretrained": pre} if arch == "mobilev3_small" else {}
        model = build_model(arch, **kw)
        train_params = sum(p.numel() for p in model.parameters())
        onnx_p = out_dir / f"{tag}.onnx"
        exp_info = export_to_onnx(model, onnx_p, input_hw=hw)

        fused_m = build_model(arch, **kw)
        fused_m.eval()
        fused_m.switch_to_deploy()
        prof = profile_pytorch_macs_and_mem(fused_m, hw)

        results["candidates"].append({
            "name": tag,
            "arch": arch,
            "train_params": int(train_params),
            "deploy_fused_params": exp_info["fused_parameters"],
            **prof,
            "file_size_mb": exp_info["file_size_mb"],
            "reparam_parity_diff": exp_info["reparam_fusion_max_abs_diff"],
            "ort_parity_diff": exp_info["onnx_ort_max_abs_diff"],
            "op_counts": exp_info["op_counts"],
            "bench_4t": bench_ort_session(onnx_p, threads=4, postproc_kind="ours"),
            "bench_1t": bench_ort_session(onnx_p, threads=1, postproc_kind="ours"),
        })

    rep_p = PROJECT_ROOT / "reports" / "04_architecture_profile_benchmark.json"
    rep_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
