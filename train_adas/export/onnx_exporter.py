"""ONNX & Edge Deployment Exporter with Re-parameterization Fusion & Parity Check."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeDeployWrapper(nn.Module):
    """Wraps a fused multi-task model for fast, ScatterND-free ONNX Runtime CPU inference.

    Outputs:
      - `road_mask`: `[B, H, W]` (`uint8` class ID via in-graph C++ ArgMax — cuts memory transfer 32x!)
      - `lane_mask`: `[B, H, W]` (`uint8` class ID via in-graph C++ ArgMax)
      - `det_hm`:    `[B, C_det, H/8, W/8]` (Sigmoid probability)
      - `det_hm_max`:`[B, C_det, H/8, W/8]` (3x3 MaxPool for O(1) peak-picking NMS!)
      - `det_reg`:   `[B, 4, H/8, W/8]` (`dx, dy, log_w, log_h`)
    """
    def __init__(self, base_model: nn.Module, lane_fg_boost: float = 0.45):
        super().__init__()
        self.model = base_model
        bias = torch.tensor([0.0] + [float(lane_fg_boost)] * 8, dtype=torch.float32).view(1, 9, 1, 1)
        self.register_buffer("lane_bias", bias, persistent=False)

    def forward(self, images: torch.Tensor):
        out = self.model(images)
        road_id = torch.argmax(out["road_logits"], dim=1).to(torch.uint8)
        # Pure out-of-place Add (zero ScatterND ops on ARM / ONNX Runtime CPU!)
        c_lane = out["lane_logits"].shape[1]
        lane_adj = out["lane_logits"] + self.lane_bias[:, :c_lane]
        lane_id = torch.argmax(lane_adj, dim=1).to(torch.uint8)
        hm_prob = torch.sigmoid(out["det_hm"])
        hm_max = F.max_pool2d(hm_prob, kernel_size=3, stride=1, padding=1)
        return road_id, lane_id, hm_prob, hm_max, out["det_reg"]


def decode_center_detections(
    hm_prob: np.ndarray,
    hm_max: np.ndarray,
    reg: np.ndarray,
    conf_thresh: float = 0.30,
    stride: int = 8,
    max_det: int = 50,
    img_w: int = 320,
    img_h: int = 240,
) -> np.ndarray:
    """Fast O(K) NumPy decoder for CenterNet-lite stride-8 outputs -> `[N, 6]` `[x1,y1,x2,y2,score,cls]`."""
    # hm_prob: [1, C, H8, W8], reg: [1, 4, H8, W8]
    hm = hm_prob[0]
    hmax = hm_max[0]
    rg = reg[0]
    keep = (hm >= conf_thresh) & (np.abs(hm - hmax) < 1e-6)
    cls_ids, ys, xs = np.nonzero(keep)
    if len(cls_ids) == 0:
        return np.empty((0, 6), dtype=np.float32)

    scores = hm[cls_ids, ys, xs]
    if len(scores) > max_det:
        order = np.argsort(-scores)[:max_det]
        cls_ids, ys, xs, scores = cls_ids[order], ys[order], xs[order], scores[order]

    dx = rg[0, ys, xs]
    dy = rg[1, ys, xs]
    bw = np.exp(np.clip(rg[2, ys, xs], -3.0, 5.0)) * stride
    bh = np.exp(np.clip(rg[3, ys, xs], -3.0, 5.0)) * stride

    cx = (xs.astype(np.float32) + dx) * stride
    cy = (ys.astype(np.float32) + dy) * stride

    x1 = np.clip(cx - bw * 0.5, 0.0, img_w - 1.0)
    y1 = np.clip(cy - bh * 0.5, 0.0, img_h - 1.0)
    x2 = np.clip(cx + bw * 0.5, 0.0, img_w - 1.0)
    y2 = np.clip(cy + bh * 0.5, 0.0, img_h - 1.0)

    return np.column_stack([x1, y1, x2, y2, scores.astype(np.float32), cls_ids.astype(np.float32)]).astype(np.float32)


def export_to_onnx(
    model: nn.Module,
    out_path: Path,
    input_hw: tuple[int, int] = (240, 320),
    opset: int = 13,
) -> dict:
    """Fuse RepConv blocks, verify PyTorch fusion parity, export static ONNX, and verify ORT parity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = input_hw
    dummy = torch.randn(1, 3, h, w, dtype=torch.float32)

    orig_model = copy.deepcopy(model).cpu().eval()
    fused_model = copy.deepcopy(model).cpu().eval()
    fused_model.switch_to_deploy()
    fused_model.eval()

    with torch.no_grad():
        out_orig = EdgeDeployWrapper(orig_model)(dummy)
        wrapper = EdgeDeployWrapper(fused_model).eval()
        out_fused = wrapper(dummy)

    reparam_max_diff = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(out_orig, out_fused))

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        opset_version=opset,
        input_names=["images"],
        output_names=["road_mask", "lane_mask", "det_hm", "det_hm_max", "det_reg"],
        do_constant_folding=True,
        dynamo=False,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"images": dummy.numpy()})
    # Float parity check on float tensors (det_hm, det_hm_max, det_reg) + exact match check on masks
    ort_max_diff = max(float(np.max(np.abs(a.numpy().astype(np.float32) - b.astype(np.float32)))) for a, b in zip(out_fused[2:], ort_outs[2:]))
    mask_mismatch_px = int(np.sum(out_fused[0].numpy() != ort_outs[0]) + np.sum(out_fused[1].numpy() != ort_outs[1]))

    from collections import Counter
    op_counts = dict(Counter(n.op_type for n in onnx_model.graph.node).most_common())
    fused_params = sum(p.numel() for p in fused_model.parameters())

    return {
        "onnx_path": str(out_path),
        "input_shape": [1, 3, h, w],
        "file_size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
        "fused_parameters": int(fused_params),
        "reparam_fusion_max_abs_diff": reparam_max_diff,
        "onnx_ort_max_abs_diff": ort_max_diff,
        "onnx_mask_mismatch_pixels": mask_mismatch_px,
        "op_counts": op_counts,
    }
