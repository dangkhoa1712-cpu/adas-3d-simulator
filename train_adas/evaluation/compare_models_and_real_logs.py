"""Holdout Test Evaluation & Real OV5647 Raspberry Pi Log Comparison vs TriLiteNet (Stage 12, 15, 16).

1. Evaluates trained Task B checkpoints on the locked holdout test split (`synth_full_v1/splits/test.txt`).
2. Tests out-of-simulator generalization on REAL OV5647 camera images captured on the Raspberry Pi
   (`ADAS_XE/log_tu_pi/`), including documented failure frames (`f8_008.png`, `f8_012.png`, `f8_014.png`,
   `f8_018.png`, `khung_moi_005.png`, and `evidence/*_raw.png`), side-by-side against `TriLiteNet-Tiny-256`
   using the exact `road_assessment.assess()` control gate of the car!
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PI_RECOVERY_DIR = PROJECT_ROOT.parent / "ADAS_XE" / "pi_recovery_moi_nhat"
for p in (PROJECT_ROOT, PI_RECOVERY_DIR):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from deployment.pi_adas_adapter import PiADASModelAdapter  # noqa: E402
from evaluation.metrics import MultiTaskEvaluator  # noqa: E402
from models.architectures import build_model  # noqa: E402
from road_assessment import assess as pi_road_assess  # noqa: E402
from training.dataset import ADASMultiTaskDataset  # noqa: E402


class TriLiteNetBaselineRunner:
    """Runs the archived `trilitenet-tiny-256-fp32.onnx` baseline with its exact letterbox preprocessing."""

    def __init__(self, tar_gz_path: Path, threads: int = 4):
        with tarfile.open(tar_gz_path, "r:gz") as tf:
            onnx_bytes = tf.extractfile("tiny256/fallback/weights/trilitenet-tiny-256-fp32.onnx").read()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.size = (256, 256)

    def predict(self, bgr: np.ndarray, conf: float = 0.25):
        h, w = bgr.shape[:2]
        mh, mw = self.size
        ratio = min(mw / w, mh / h)
        nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
        left, top = (mw - nw) // 2, (mh - nh) // 2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas = np.full((mh, mw, 3), 114, dtype=np.uint8)
        canvas[top : top + nh, left : left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        tensor = canvas.astype(np.float32) / 255.0
        tensor = (tensor - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])

        det, road, lane = self.sess.run(["det_out", "drive_area_seg", "lane_line_seg"], {self.in_name: tensor})
        r_crop = road[0, :, top : top + nh, left : left + nw]
        l_crop = lane[0, :, top : top + nh, left : left + nw]
        road_bin = cv2.resize(r_crop.argmax(axis=0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        lane_bin = cv2.resize(l_crop.argmax(axis=0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

        rows = det[0]
        scores = rows[:, 4] * rows[:, 5]
        keep = (rows[:, 4] > conf) & (scores > conf) & (rows[:, 2] > 0) & (rows[:, 3] > 0)
        rows, scores = rows[keep], scores[keep]
        if len(rows) == 0:
            boxes = np.empty((0, 6), dtype=np.float32)
        else:
            bxy = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2), axis=1)
            order = np.argsort(-scores)[:30]
            bxy, scores = bxy[order], scores[order]
            bxy[:, [0, 2]] = np.clip((bxy[:, [0, 2]] - left) * w / nw, 0, w - 1)
            bxy[:, [1, 3]] = np.clip((bxy[:, [1, 3]] - top) * h / nh, 0, h - 1)
            boxes = np.column_stack([bxy, scores, np.zeros(len(scores))]).astype(np.float32)
        return boxes, road_bin, lane_bin

    @staticmethod
    def annotate(bgr: np.ndarray, boxes: np.ndarray, road_bin: np.ndarray, lane_bin: np.ndarray) -> np.ndarray:
        ov = bgr.copy()
        ov[road_bin == 1] = (40, 200, 40)
        ov[lane_bin == 1] = (0, 0, 255)
        vis = cv2.addWeighted(bgr, 0.58, ov, 0.42, 0)
        for x1, y1, x2, y2, sc, _ in boxes:
            cv2.rectangle(vis, (round(x1), round(y1)), (round(x2), round(y2)), (255, 200, 0), 2)
            cv2.putText(vis, f"veh {sc:.2f}", (round(x1), max(14, round(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)
        return vis


def evaluate_holdout_test(ckpt_path: Path, dataset_dir: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = state["arch"]
    in_hw = tuple(state["input_hw"])
    kw = {"pretrained": False} if arch == "mobilev3_small" else {}
    model = build_model(arch, **kw).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    ds = ADASMultiTaskDataset(dataset_dir, split="test", input_hw=in_hw, augment=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    ev = MultiTaskEvaluator()
    with torch.no_grad():
        for batch in loader:
            preds = model(batch["image"].to(device))
            ev.update(preds, batch)
    return ev.compute()


def collect_real_pi_images(log_root: Path, max_imgs: int = 40) -> list[Path]:
    selected: list[Path] = []
    # Prioritize documented key frames at top level of `log_tu_pi`
    for top_p in sorted(log_root.glob("*.png")):
        selected.append(top_p)
    # Sample across distinct Pi sessions (`*_raw.png`)
    raw_files = sorted([p for p in log_root.rglob("*_raw.png") if "_to_delete" not in str(p)])
    if raw_files:
        idxs = np.linspace(0, len(raw_files) - 1, min(max_imgs - len(selected), len(raw_files)), dtype=int)
        for i in idxs:
            selected.append(raw_files[int(i)])
    return selected


def compare_on_real_pi_logs(onnx_models: dict[str, Path], out_dir: Path) -> dict:
    log_root = PROJECT_ROOT.parent / "ADAS_XE" / "log_tu_pi"
    tar_p = PROJECT_ROOT.parent / "TEST_TINY256" / "Tiny256_test.tar.gz"
    out_dir.mkdir(parents=True, exist_ok=True)

    real_imgs = collect_real_pi_images(log_root, max_imgs=35)
    tri = TriLiteNetBaselineRunner(tar_p) if tar_p.exists() else None
    adapters = {name: PiADASModelAdapter(p) for name, p in onnx_models.items()}

    stats: dict[str, dict] = {}
    all_names = (["TriLiteNet-Tiny-256"] if tri else []) + list(adapters.keys())
    for n in all_names:
        stats[n] = {"total": 0, "clear_candidate": 0, "degraded": 0, "lost": 0, "ego_lane_found": 0, "road_pixel_ratio_mean": []}

    for idx, img_p in enumerate(real_imgs):
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        panels = []
        raw_panel = bgr.copy()
        cv2.putText(raw_panel, f"RAW OV5647: {img_p.name}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(raw_panel)

        if tri is not None:
            boxes, r_bin, l_bin = tri.predict(bgr)
            info = pi_road_assess(r_bin, l_bin)
            st = stats["TriLiteNet-Tiny-256"]
            st["total"] += 1
            q = info["quality"]
            st["clear_candidate" if q == "CLEAR_CANDIDATE" else ("degraded" if q == "DEGRADED" else "lost")] += 1
            if info.get("ego_valid"):
                st["ego_lane_found"] += 1
            st["road_pixel_ratio_mean"].append(float(np.mean(r_bin == 1)))
            vis = tri.annotate(bgr, boxes, r_bin, l_bin)
            cv2.putText(vis, f"TriLiteNet | {q} | {info['center_source']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(vis)

        for name, adp in adapters.items():
            (boxes, r_bin, l_bin), _ = adp.predict(bgr)
            info = pi_road_assess(r_bin, l_bin)
            st = stats[name]
            st["total"] += 1
            q = info["quality"]
            st["clear_candidate" if q == "CLEAR_CANDIDATE" else ("degraded" if q == "DEGRADED" else "lost")] += 1
            if info.get("ego_valid"):
                st["ego_lane_found"] += 1
            st["road_pixel_ratio_mean"].append(float(np.mean(r_bin == 1)))
            vis = adp.annotate(bgr, boxes, r_bin, l_bin)
            cv2.putText(vis, f"{name} | {q} | {info['center_source']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(vis)

        if idx < 16 or img_p.name.startswith(("f8_", "khung_")):
            # Resize panels to uniform width for clean side-by-side strip
            resized_p = [cv2.resize(p, (420, round(h * 420 / w))) for p in panels]
            cv2.imwrite(str(out_dir / f"real_{idx:02d}_{img_p.stem}.jpg"), np.hstack(resized_p), [cv2.IMWRITE_JPEG_QUALITY, 92])

    for n, st in stats.items():
        tot = max(1, st["total"])
        st["clear_rate"] = round(st["clear_candidate"] / tot, 4)
        st["lost_rate"] = round(st["lost"] / tot, 4)
        st["ego_lane_rate"] = round(st["ego_lane_found"] / tot, 4)
        st["road_pixel_ratio_mean"] = round(float(np.mean(st["road_pixel_ratio_mean"])), 4) if st["road_pixel_ratio_mean"] else 0.0

    return {"num_real_ov5647_frames": len(real_imgs), "models": stats, "visual_comparisons_dir": str(out_dir)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "datasets" / "synth_full_v1")
    ap.add_argument("--experiments", nargs="+", required=True)
    ap.add_argument("--report-out", type=Path, default=PROJECT_ROOT / "reports" / "05_final_evaluation_and_comparison.json")
    args = ap.parse_args()

    holdout_results = {}
    onnx_map = {}
    for exp in args.experiments:
        ckpt = PROJECT_ROOT / "checkpoints" / exp / "best.pt"
        onnx_p = PROJECT_ROOT / "checkpoints" / exp / f"{exp}_best.onnx"
        if ckpt.exists():
            holdout_results[exp] = evaluate_holdout_test(ckpt, args.dataset)
        if onnx_p.exists():
            onnx_map[exp] = onnx_p

    real_comp = compare_on_real_pi_logs(onnx_map, PROJECT_ROOT / "reports" / "real_ov5647_comparisons")
    final_rep = {"holdout_test_metrics": holdout_results, "real_ov5647_pi_log_evaluation": real_comp}
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(final_rep, indent=2), encoding="utf-8")
    print(json.dumps(final_rep, indent=2))


if __name__ == "__main__":
    main()
