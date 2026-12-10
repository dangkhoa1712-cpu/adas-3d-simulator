"""Non-invasive Drop-in Adapter integrating Task B Models into the Raspberry Pi ADAS Pipeline (Stage 14).

Preserves 100% compatibility with `ADAS_XE/pi_recovery_moi_nhat/run.py`, `road_assessment.py`,
`adas_policy.py`, and ESP32-S3 UART protocol (`ASSIST,<phase>,<angle>`):
- Never modifies ESP32 firmware or disables Fail-safe / Manual Override / FRESH timeouts.
- Implements `predict(frame, confidence=0.25, iou=0.45) -> ((boxes, road_bin, lane_bin), timing_dict)`.
- Also exposes rich multi-class semantic predictions (`last_road_mc`, `last_lane_mc`) and fine-grained
  obstacle classes (`0:car, 1:truck, 2:cone, 3:barrier`) for advanced policies.
"""
from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort

if __package__:
    from .ego_lane import EgoLaneTracker
else:
    from ego_lane import EgoLaneTracker

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DET_CLASS_NAMES = {0: "car", 1: "truck", 2: "cone", 3: "barrier"}


class PiADASModelAdapter:
    """Drop-in replacement for `ExperimentModel` on Raspberry Pi 4 (ONNX Runtime CPU)."""

    def __init__(self, onnx_path: str | Path, threads: int = 4, spin: bool = False):
        self.onnx_path = Path(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if not spin:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        _, _, self.in_h, self.in_w = [int(d) for d in inp.shape]
        self.out_names = [o.name for o in self.session.get_outputs()]

        self.reset_tracking()

        # Rich multi-class cache from most recent frame (non-breaking extension)
        self.last_road_multiclass: np.ndarray | None = None
        self.last_lane_multiclass: np.ndarray | None = None

    def reset_tracking(self):
        """Start an independent image/video stream without stale lane state."""
        self.lane_tracker = EgoLaneTracker()
        self.last_ego_lane_bounds = np.empty((0, 3), dtype=np.float32)
        self.last_ego_lane_status = "lost"

    def _decode_boxes(
        self,
        hm_prob: np.ndarray,
        hm_max: np.ndarray,
        reg: np.ndarray,
        confidence: float,
        orig_w: int,
        orig_h: int,
        stride: int = 8,
        max_det: int = 50,
    ) -> np.ndarray:
        hm = hm_prob[0]
        hmax = hm_max[0]
        rg = reg[0]
        keep = (hm >= confidence) & (np.abs(hm - hmax) < 1e-6)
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

        sx = orig_w / float(self.in_w)
        sy = orig_h / float(self.in_h)
        x1 = np.clip((cx - bw * 0.5) * sx, 0.0, orig_w - 1.0)
        y1 = np.clip((cy - bh * 0.5) * sy, 0.0, orig_h - 1.0)
        x2 = np.clip((cx + bw * 0.5) * sx, 0.0, orig_w - 1.0)
        y2 = np.clip((cy + bh * 0.5) * sy, 0.0, orig_h - 1.0)

        boxes = np.column_stack([x1, y1, x2, y2, scores.astype(np.float32), cls_ids.astype(np.float32)]).astype(np.float32)
        # Filter degenerate border slivers (e.g. 2px screen-recording window frame edges)
        bw_px = boxes[:, 2] - boxes[:, 0]
        bh_px = boxes[:, 3] - boxes[:, 1]
        min_dim = max(4.0, 0.008 * min(orig_w, orig_h))
        at_border = (boxes[:, 0] <= 2.0) | (boxes[:, 2] >= orig_w - 3.0) | (boxes[:, 1] <= 2.0) | (boxes[:, 3] >= orig_h - 3.0)
        sliver = at_border & ((bw_px < 2.2 * min_dim) | (bh_px < 2.2 * min_dim) | (np.minimum(bw_px, bh_px) / np.maximum(1.0, np.maximum(bw_px, bh_px)) < 0.22))
        keep_geom = (bw_px >= min_dim) & (bh_px >= min_dim) & (~sliver)
        boxes = boxes[keep_geom]
        if len(boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)

        # Group-aware Containment NMS:
        # - Vehicle group {0:car, 1:truck}: suppresses cross-class duplicates (IoU > 0.45 or IoMin > 0.68 so a truck bumper isn't double-boxed as a car)
        # - Obstacle group {2:cone, 3:barrier}: suppresses same-class IoU > 0.48, never letting a front cone delete a barrier/vehicle behind it
        order = np.argsort(-boxes[:, 4])
        kept = []
        areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        while len(order) > 0:
            i = order[0]
            kept.append(i)
            if len(order) == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / np.maximum(1e-6, areas[i] + areas[rest] - inter)
            iomin = inter / np.maximum(1e-6, np.minimum(areas[i], areas[rest]))

            ci = int(boxes[i, 5])
            cr = boxes[rest, 5].astype(np.int32)
            same_cls = cr == ci
            both_veh = (ci in (0, 1)) & ((cr == 0) | (cr == 1))
            # Also deduplicate high-overlap cross-class collisions (IoU > 0.58, e.g. distant car vs barrier)
            suppress = (same_cls & (iou > 0.48)) | (both_veh & ((iou > 0.45) | (iomin > 0.68))) | (iou > 0.58)
            order = rest[~suppress]
        return boxes[kept]

    def predict(self, frame_bgr: np.ndarray, confidence: float = 0.25, iou: float = 0.45):
        """Exact interface match for `ADAS_XE/pi_recovery_moi_nhat/run.py`."""
        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)
        tensor = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
        t1 = time.perf_counter()

        road_id, lane_id, hm_prob, hm_max, reg = self.session.run(self.out_names, {self.input_name: tensor})
        t2 = time.perf_counter()

        road_mc = cv2.resize(road_id[0], (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        lane_mc = cv2.resize(lane_id[0], (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        # Suppress spurious lane pixels along 1..4px screen-recording window frames (where adjacent road_mc == 0)
        bp = max(3, int(round(0.005 * min(orig_h, orig_w))))
        for sl_border, sl_inner in (
            ((slice(0, bp), slice(None)), (slice(bp, bp * 2), slice(None))),
            ((slice(orig_h - bp, orig_h), slice(None)), (slice(orig_h - bp * 2, orig_h - bp), slice(None))),
            ((slice(None), slice(0, bp)), (slice(None), slice(bp, bp * 2))),
            ((slice(None), slice(orig_w - bp, orig_w)), (slice(None), slice(orig_w - bp * 2, orig_w - bp))),
        ):
            no_road_near = (road_mc[sl_inner] != 1)
            if np.mean(no_road_near) > 0.5:
                # Zero lane markings on window border strip where road is not present
                mask_b = lane_mc[sl_border]
                mask_b[np.broadcast_to(no_road_near.mean(axis=0 if sl_border[0] != slice(None) else 1, keepdims=True) > 0.5, mask_b.shape)] = 0

        self.last_road_multiclass = road_mc
        self.last_lane_multiclass = lane_mc

        # Map to binary {0, 1} expected by `road_assessment.py` & `adas_policy.py`:
        # road == 1 strictly represents safe drivable road (excludes off-road=0, shoulder=2, and obstacles!)
        road_bin = (road_mc == 1).astype(np.uint8)
        lane_bin = (lane_mc >= 1).astype(np.uint8)
        boxes = self._decode_boxes(hm_prob, hm_max, reg, confidence=confidence, orig_w=orig_w, orig_h=orig_h)
        # Filter low-confidence off-road roadside guardrail ghosts that have no drivable road near their base
        if len(boxes) > 0:
            keep_onroad = []
            for bi, (bx1, by1, bx2, by2, bsc, bcid) in enumerate(boxes):
                if bsc >= 0.56:
                    keep_onroad.append(bi)
                    continue
                bw_b = max(4.0, bx2 - bx1)
                bh_b = max(4.0, by2 - by1)
                rx1 = max(0, int(round(bx1 - 0.30 * bw_b)))
                rx2 = min(orig_w, int(round(bx2 + 0.30 * bw_b)) + 1)
                ry1 = max(0, int(round(by1 + 0.50 * bh_b)))
                ry2 = min(orig_h, int(round(by2 + 0.35 * bh_b + 6.0)) + 1)
                patch = road_bin[ry1:ry2, rx1:rx2]
                if patch.size > 0 and float(patch.mean()) >= 0.04:
                    keep_onroad.append(bi)
            boxes = boxes[keep_onroad] if keep_onroad else np.empty((0, 6), dtype=np.float32)
        t3 = time.perf_counter()

        timing = {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "inference_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
        }
        return (boxes, road_bin, lane_bin), timing

    def annotate(self, frame_bgr: np.ndarray, boxes: np.ndarray, road_bin: np.ndarray, lane_bin: np.ndarray) -> np.ndarray:
        """Render clear lane-separated visualization (Ego lane vs Side lanes + crisp lane lines + boxes)."""
        h, w = frame_bgr.shape[:2]
        overlay = frame_bgr.copy()

        # Follow the lane enclosing the vehicle, seeded near the camera.
        if not hasattr(self, "lane_tracker"):
            self.reset_tracking()
        src_lane = lane_bin
        lane_mc = None
        if self.last_lane_multiclass is not None and self.last_lane_multiclass.shape == road_bin.shape:
            lane_mc = self.last_lane_multiclass
            src_lane = (lane_mc > 0).astype(np.uint8)
        bounds = self.lane_tracker.update(road_bin, src_lane, lane_multiclass=lane_mc)
        self.last_ego_lane_bounds = bounds
        self.last_ego_lane_status = self.lane_tracker.status
        ego_mask = np.zeros((h, w), dtype=np.uint8)
        side_mask = road_bin.copy()
        ego_centers = []
        for y, xl_raw, xr_raw in bounds:
            y = int(y)
            xl, xr = np.clip(np.rint([xl_raw, xr_raw]), 0, w - 1).astype(int)
            if xr <= xl:
                continue
            ego_mask[y, xl:xr + 1] = road_bin[y, xl:xr + 1]
            side_mask[y, xl:xr + 1] = 0
            center = int(round((xl_raw + xr_raw) / 2))
            if y % 6 == 0 and 0 <= center < w and road_bin[y, center]:
                ego_centers.append((center, y))

        # Color Ego Lane (bright green) vs Adjacent Lanes (sky blue/cyan)
        overlay[side_mask == 1] = (180, 140, 30)   # Adjacent lanes: muted blue-teal
        overlay[ego_mask == 1] = (40, 210, 40)     # Ego lane: bright green
        vis = cv2.addWeighted(frame_bgr, 0.56, overlay, 0.44, 0)

        # 2. Draw crisp, high-contrast lane markings on top (slightly dilated for visibility)
        k_vis = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        if self.last_lane_multiclass is not None and self.last_lane_multiclass.shape == road_bin.shape:
            mc = self.last_lane_multiclass
            for cid, col in ((1, (0, 235, 255)), (2, (0, 60, 255)), (3, (255, 110, 0)), (4, (255, 0, 220))):
                m = cv2.dilate((mc == cid).astype(np.uint8), k_vis) > 0
                if np.any(m):
                    vis[m] = (0.15 * vis[m] + 0.85 * np.array(col, dtype=np.float32)).astype(np.uint8)
        else:
            m = cv2.dilate(lane_bin, k_vis) > 0
            vis[m] = (0, 0, 255)

        # 3. Draw Ego-Lane centerline guide
        if len(ego_centers) >= 2:
            pts = np.array(ego_centers, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=False, color=(255, 255, 255), thickness=2, lineType=cv2.LINE_AA)

        # 4. Draw Object Detection boxes
        for x1, y1, x2, y2, score, cid in boxes:
            cname = DET_CLASS_NAMES.get(int(cid), "obj")
            col = (0, 220, 255) if int(cid) in (0, 1) else (0, 100, 255)
            cv2.rectangle(vis, (round(x1), round(y1)), (round(x2), round(y2)), col, 2)
            cv2.putText(
                vis,
                f"{cname} {score:.2f}",
                (round(x1), max(16, round(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                col,
                2,
                cv2.LINE_AA,
            )

        # Compact legend
        cv2.rectangle(vis, (0, 0), (w, 24), (20, 20, 20), -1)
        cv2.putText(
            vis,
            f"Lane: {self.last_ego_lane_status} | Ego: Green | Adjacent: Teal | Center: White",
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        return vis
