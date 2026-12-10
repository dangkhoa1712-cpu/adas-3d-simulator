"""Self-contained Edge Hardware Benchmark Suite for Raspberry Pi 4 & Windows Host (Stage 13 & 16).

Can be copied directly to Raspberry Pi 4 (`/home/phuong/Khoa_da2/...`) with zero PyTorch dependency
(requires only `numpy`, `opencv-python`, `onnxruntime`).
Logs:
- CPU model, OS, thread count, thermal & throttling status (`vcgencmd` on Raspberry Pi)
- Process RSS RAM (MB) & Model size (MB)
- Mean / Median / P95 / P99 latency breakdown (`preprocess`, `inference`, `postprocess`, `end_to_end`) and FPS.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def read_pi_thermals() -> dict:
    info = {}
    for key, arg in (("temp", "measure_temp"), ("throttled", "get_throttled")):
        try:
            out = subprocess.check_output(["vcgencmd", arg], stderr=subprocess.DEVNULL, timeout=1.5).decode().strip()
            info[key] = out
        except Exception:
            info[key] = "N/A (not Raspberry Pi OS)"
    return info


def read_rss_mb() -> float:
    try:
        if os.name == "posix" and Path("/proc/self/status").exists():
            for ln in Path("/proc/self/status").read_text().splitlines():
                if ln.startswith("VmRSS:"):
                    return round(int(ln.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return -1.0


def benchmark_onnx_model(onnx_path: Path, threads: int = 4, warmup: int = 20, runs: int = 150) -> dict:
    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    _, _, in_h, in_w = [int(d) for d in inp.shape]
    out_names = [o.name for o in sess.get_outputs()]
    is_new_arch = "road_mask" in out_names

    rng = np.random.default_rng(2026)
    frames = [rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8) for _ in range(8)]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    thermals_before = read_pi_thermals()

    def step(frame: np.ndarray):
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA)
        tensor = np.ascontiguousarray(((resized.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None])
        t1 = time.perf_counter()
        outs = sess.run(out_names, {inp.name: tensor})
        t2 = time.perf_counter()
        if is_new_arch:
            road_id, lane_id, hm, hmax, reg = outs
            rm = cv2.resize(road_id[0], (640, 480), interpolation=cv2.INTER_NEAREST)
            lm = cv2.resize(lane_id[0], (640, 480), interpolation=cv2.INTER_NEAREST)
            keep = (hm[0] >= 0.30) & (np.abs(hm[0] - hmax[0]) < 1e-6)
            _ = (rm, lm, np.nonzero(keep))
        else:
            det, road, lane = outs
            rm = cv2.resize(road[0].argmax(axis=0).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
            lm = cv2.resize(lane[0].argmax(axis=0).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
            scores = det[0][:, 4] * det[0][:, 5]
            _ = (rm, lm, det[0][scores >= 0.30])
        t3 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0

    for i in range(warmup):
        step(frames[i % len(frames)])

    cpu_t0 = time.process_time()
    wall_t0 = time.perf_counter()
    pre_ms, inf_ms, post_ms = [], [], []
    for i in range(runs):
        a, b, c = step(frames[i % len(frames)])
        pre_ms.append(a)
        inf_ms.append(b)
        post_ms.append(c)
    wall_elapsed = time.perf_counter() - wall_t0
    cpu_elapsed = time.process_time() - cpu_t0
    thermals_after = read_pi_thermals()

    e2e = np.array(pre_ms) + np.array(inf_ms) + np.array(post_ms)

    def stats_of(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": round(float(np.mean(a)), 3),
            "median": round(float(np.median(a)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
        }

    return {
        "model_path": str(onnx_path),
        "file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "input_hw": [in_h, in_w],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "ort_version": ort.__version__,
        "threads": threads,
        "runs": runs,
        "rss_ram_mb": read_rss_mb(),
        "avg_cpu_cores_used": round(cpu_elapsed / max(1e-6, wall_elapsed), 2),
        "thermals_before": thermals_before,
        "thermals_after": thermals_after,
        "preprocess_ms": stats_of(pre_ms),
        "inference_ms": stats_of(inf_ms),
        "postprocess_ms": stats_of(post_ms),
        "end_to_end_ms": stats_of(e2e),
        "steady_e2e_fps": round(runs / max(1e-6, wall_elapsed), 2),
        "median_infer_only_fps": round(1000.0 / max(1e-6, float(np.median(inf_ms))), 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Benchmark ONNX model latency, RAM, CPU, and Pi 4 thermals.")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=150)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = benchmark_onnx_model(args.model, threads=args.threads, runs=args.runs)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
