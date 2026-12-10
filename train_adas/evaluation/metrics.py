"""Comprehensive Multi-Task & ADAS Domain Metrics (Stage 12).

Evaluates:
1. Road Segmentation: Per-class IoU, mIoU, Drivable Binary IoU, Dice, Precision, Recall.
2. Lane Segmentation: Binary Lane IoU/Dice/Precision/Recall, Per-type F1 (dashed, solid, edge),
   plus ADAS Ego-Lane Center Error & Valid Ego-Lane Rate using the actual `ego_lane()` logic
   from `ADAS_XE/pi_recovery_moi_nhat/road_assessment.py`!
3. Object Detection: Precision, Recall, mAP@50, mAP@50:95, False Positives/frame, False Negatives.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PI_RECOVERY_DIR = PROJECT_ROOT.parent / "ADAS_XE" / "pi_recovery_moi_nhat"
if PI_RECOVERY_DIR.exists() and str(PI_RECOVERY_DIR) not in sys.path:
    sys.path.insert(0, str(PI_RECOVERY_DIR))

try:
    from road_assessment import ego_lane as pi_ego_lane
except Exception:
    pi_ego_lane = None

from export.onnx_exporter import decode_center_detections


def compute_box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute `[N, M]` IoU matrix between `boxes1 [N, 4]` and `boxes2 [M, 4]` in xyxy format."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    a2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    union = a1[:, None] + a2[None, :] - inter + 1e-7
    return inter / union


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trapz_fn(np.interp(x, mrec, mpre), x))


class MultiTaskEvaluator:
    def __init__(self, num_road_classes: int = 3, num_lane_classes: int = 5, num_det_classes: int = 4):
        self.num_road = num_road_classes
        self.num_lane = num_lane_classes
        self.num_det = num_det_classes
        self.reset()

    def reset(self):
        self.road_cm = np.zeros((self.num_road, self.num_road), dtype=np.int64)
        self.lane_cm = np.zeros((self.num_lane, self.num_lane), dtype=np.int64)
        self.det_records: list[tuple[np.ndarray, np.ndarray]] = []  # (preds [P,6], gts [G,5])
        self.ego_center_errors: list[float] = []
        self.ego_gt_valid_frames = 0
        self.ego_pred_matched_frames = 0
        self.ego_lost_frames = 0
        self.num_frames = 0

    @staticmethod
    def _update_cm(cm: np.ndarray, pred: np.ndarray, gt: np.ndarray, num_c: int):
        valid = (gt >= 0) & (gt < num_c)
        if not np.any(valid):
            return
        idx = gt[valid].astype(np.int64) * num_c + pred[valid].astype(np.int64)
        counts = np.bincount(idx, minlength=num_c * num_c)
        cm += counts.reshape((num_c, num_c))

    @torch.no_grad()
    def update(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], conf_thresh: float = 0.25):
        road_p = preds["road_logits"].argmax(dim=1).cpu().numpy()
        lane_p = preds["lane_logits"].argmax(dim=1).cpu().numpy()
        road_g = batch["road_mask"].cpu().numpy()
        lane_g = batch["lane_mask"].cpu().numpy()
        tv = batch["task_valid"].cpu().numpy()

        hm_prob = torch.sigmoid(preds["det_hm"])
        hm_max = F.max_pool2d(hm_prob, kernel_size=3, stride=1, padding=1)
        hm_np = hm_prob.cpu().numpy()
        hmax_np = hm_max.cpu().numpy()
        reg_np = preds["det_reg"].cpu().numpy()
        gt_boxes_all = batch["gt_boxes"].cpu().numpy()

        bsz, in_h, in_w = road_p.shape
        for b in range(bsz):
            self.num_frames += 1
            if tv[b, 0]:
                self._update_cm(self.road_cm, road_p[b], road_g[b], self.num_road)
            if tv[b, 1]:
                self._update_cm(self.lane_cm, lane_p[b], lane_g[b], self.num_lane)

            # ADAS Ego-Lane Center Alignment check (when both road & lane are valid)
            if pi_ego_lane is not None and tv[b, 0] and tv[b, 1]:
                gt_r_bin = (road_g[b] == 1).astype(np.uint8)
                gt_l_bin = ((lane_g[b] >= 1) & (lane_g[b] <= 4)).astype(np.uint8)
                pr_r_bin = (road_p[b] == 1).astype(np.uint8)
                pr_l_bin = ((lane_p[b] >= 1) & (lane_p[b] <= 4)).astype(np.uint8)
                gt_ego = pi_ego_lane(gt_r_bin, gt_l_bin)
                if gt_ego is not None:
                    self.ego_gt_valid_frames += 1
                    pr_ego = pi_ego_lane(pr_r_bin, pr_l_bin)
                    if pr_ego is not None:
                        self.ego_pred_matched_frames += 1
                        self.ego_center_errors.append(abs(float(pr_ego["center"]) - float(gt_ego["center"])))
                    else:
                        self.ego_lost_frames += 1

            if tv[b, 2]:
                p_boxes = decode_center_detections(
                    hm_np[b : b + 1],
                    hmax_np[b : b + 1],
                    reg_np[b : b + 1],
                    conf_thresh=conf_thresh,
                    img_w=in_w,
                    img_h=in_h,
                )
                g_raw = gt_boxes_all[b]
                g_boxes = g_raw[g_raw[:, 4] >= 0]
                self.det_records.append((p_boxes, g_boxes))

    def compute(self) -> dict:
        # 1. Road Metrics
        tp_r = np.diag(self.road_cm).astype(np.float64)
        fp_r = self.road_cm.sum(axis=0) - tp_r
        fn_r = self.road_cm.sum(axis=1) - tp_r
        iou_r = tp_r / np.maximum(1.0, tp_r + fp_r + fn_r)
        dice_r = (2 * tp_r) / np.maximum(1.0, 2 * tp_r + fp_r + fn_r)
        prec_drivable = float(tp_r[1] / max(1.0, tp_r[1] + fp_r[1]))
        rec_drivable = float(tp_r[1] / max(1.0, tp_r[1] + fn_r[1]))

        # 2. Lane Metrics (Multi-class & Binary Foreground vs Background)
        tp_l = np.diag(self.lane_cm).astype(np.float64)
        fp_l = self.lane_cm.sum(axis=0) - tp_l
        fn_l = self.lane_cm.sum(axis=1) - tp_l
        f1_lane_per_cls = (2 * tp_l) / np.maximum(1.0, 2 * tp_l + fp_l + fn_l)

        # Binary lane (any lane marking 1..4 vs bg 0)
        fg_gt_fg_pred = float(self.lane_cm[1:, 1:].sum())
        bg_gt_fg_pred = float(self.lane_cm[0, 1:].sum())
        fg_gt_bg_pred = float(self.lane_cm[1:, 0].sum())
        bin_lane_iou = fg_gt_fg_pred / max(1.0, fg_gt_fg_pred + bg_gt_fg_pred + fg_gt_bg_pred)
        bin_lane_dice = (2 * fg_gt_fg_pred) / max(1.0, 2 * fg_gt_fg_pred + bg_gt_fg_pred + fg_gt_bg_pred)
        bin_lane_prec = fg_gt_fg_pred / max(1.0, fg_gt_fg_pred + bg_gt_fg_pred)
        bin_lane_rec = fg_gt_fg_pred / max(1.0, fg_gt_fg_pred + fg_gt_bg_pred)

        # 3. Object Detection Metrics (mAP@50, mAP@50:95, Precision/Recall @ IoU=0.50)
        iou_thresholds = np.linspace(0.50, 0.95, 10)
        aps_per_thresh = []
        tot_tp50, tot_fp50, tot_fn50 = 0, 0, 0

        for t_idx, thr in enumerate(iou_thresholds):
            cls_aps = []
            for cid in range(self.num_det):
                scores_all = []
                tp_flags = []
                n_gt = 0
                for p_boxes, g_boxes in self.det_records:
                    g_c = g_boxes[g_boxes[:, 4] == cid][:, :4]
                    p_c = p_boxes[p_boxes[:, 5] == cid]
                    n_gt += len(g_c)
                    if len(p_c) == 0:
                        continue
                    order = np.argsort(-p_c[:, 4])
                    p_c = p_c[order]
                    matched_g = set()
                    ious = compute_box_iou_matrix(p_c[:, :4], g_c)
                    for pi in range(len(p_c)):
                        scores_all.append(float(p_c[pi, 4]))
                        if len(g_c) > 0:
                            best_g = int(np.argmax(ious[pi]))
                            if ious[pi, best_g] >= thr and best_g not in matched_g:
                                tp_flags.append(1)
                                matched_g.add(best_g)
                            else:
                                tp_flags.append(0)
                        else:
                            tp_flags.append(0)
                if n_gt == 0:
                    continue
                if len(scores_all) == 0:
                    cls_aps.append(0.0)
                    if t_idx == 0:
                        tot_fn50 += n_gt
                    continue
                ord_all = np.argsort(-np.array(scores_all))
                tps = np.cumsum(np.array(tp_flags)[ord_all])
                fps = np.cumsum(1 - np.array(tp_flags)[ord_all])
                rec = tps / max(1, n_gt)
                prec = tps / np.maximum(1, tps + fps)
                cls_aps.append(compute_ap(rec, prec))
                if t_idx == 0:
                    # Count operating point at conf >= 0.35
                    op_mask = np.array(scores_all)[ord_all] >= 0.35
                    tp_op = int(np.array(tp_flags)[ord_all][op_mask].sum())
                    fp_op = int((1 - np.array(tp_flags)[ord_all][op_mask]).sum())
                    tot_tp50 += tp_op
                    tot_fp50 += fp_op
                    tot_fn50 += max(0, n_gt - tp_op)
            aps_per_thresh.append(float(np.mean(cls_aps)) if cls_aps else 0.0)

        map50 = aps_per_thresh[0] if aps_per_thresh else 0.0
        map50_95 = float(np.mean(aps_per_thresh)) if aps_per_thresh else 0.0
        det_prec = tot_tp50 / max(1, tot_tp50 + tot_fp50)
        det_rec = tot_tp50 / max(1, tot_tp50 + tot_fn50)

        # Composite score balancing all 3 tasks for model checkpoint selection
        composite = 0.30 * float(iou_r[1]) + 0.35 * float(bin_lane_dice) + 0.35 * float(map50)

        return {
            "composite_score": round(composite, 4),
            "road": {
                "drivable_iou": round(float(iou_r[1]), 4),
                "drivable_dice": round(float(dice_r[1]), 4),
                "drivable_precision": round(prec_drivable, 4),
                "drivable_recall": round(rec_drivable, 4),
                "shoulder_iou": round(float(iou_r[2]), 4) if self.num_road > 2 else 0.0,
                "miou": round(float(np.mean(iou_r)), 4),
            },
            "lane": {
                "binary_iou": round(float(bin_lane_iou), 4),
                "binary_dice_f1": round(float(bin_lane_dice), 4),
                "binary_precision": round(float(bin_lane_prec), 4),
                "binary_recall": round(float(bin_lane_rec), 4),
                "f1_div_dashed": round(float(f1_lane_per_cls[1]), 4) if self.num_lane > 1 else 0.0,
                "f1_div_solid": round(float(f1_lane_per_cls[2]), 4) if self.num_lane > 2 else 0.0,
                "f1_edge_solid": round(float(f1_lane_per_cls[3]), 4) if self.num_lane > 3 else 0.0,
            },
            "detection": {
                "map50": round(map50, 4),
                "map50_95": round(map50_95, 4),
                "precision_at_35": round(det_prec, 4),
                "recall_at_35": round(det_rec, 4),
                "tp": tot_tp50,
                "fp": tot_fp50,
                "fn": tot_fn50,
            },
            "adas_lane_keeping": {
                "gt_valid_ego_frames": self.ego_gt_valid_frames,
                "matched_ego_rate": round(self.ego_pred_matched_frames / max(1, self.ego_gt_valid_frames), 4),
                "lane_loss_rate": round(self.ego_lost_frames / max(1, self.ego_gt_valid_frames), 4),
                "mean_center_error_norm": round(float(np.mean(self.ego_center_errors)), 5) if self.ego_center_errors else None,
            },
        }
