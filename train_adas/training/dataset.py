"""Multi-Task ADAS Dataset Loader with Fast Resized RAM Cache, Synced Augmentation & Masked-Loss Support."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _resize_lane_mask_preserve_thin(lane_m: np.ndarray, in_w: int, in_h: int) -> np.ndarray:
    """Downsample lane mask without erasing 1-2px distant curved dashes/road-edges via INTER_NEAREST aliasing."""
    orig_h, orig_w = lane_m.shape[:2]
    nearest = cv2.resize(lane_m, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
    if orig_h <= in_h or orig_w <= in_w:
        return nearest
    # Map 255 (ignore) to 0 temporarily so max-pooling strictly pools foreground lane classes 1..4
    fg = np.where(lane_m == 255, 0, lane_m).astype(np.uint8)
    if orig_h == 2 * in_h and orig_w == 2 * in_w:
        pooled = fg.reshape(in_h, 2, in_w, 2).max(axis=(1, 3))
    else:
        ky = max(2, int(round(orig_h / float(in_h))))
        kx = max(2, int(round(orig_w / float(in_w))))
        dil = cv2.dilate(fg, np.ones((ky, kx), dtype=np.uint8))
        pooled = cv2.resize(dil, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
    # Apply thin-line preservation only in the upper/mid image (y < 68% height) so close thick dashes stay crisp
    cut_y = int(round(0.68 * in_h))
    out = nearest.copy()
    valid_top = nearest[:cut_y, :] != 255
    out[:cut_y, :][valid_top] = np.maximum(nearest[:cut_y, :][valid_top], pooled[:cut_y, :][valid_top])
    return out


def draw_umich_gaussian(heatmap: np.ndarray, center: tuple[int, int], radius: int):
    diameter = 2 * radius + 1
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    sigma = diameter / 6.0
    g = np.exp(-(x * x + y * y) / (2 * sigma * sigma)).astype(np.float32)
    cx, cy = center
    h, w = heatmap.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    if left + right <= 0 or top + bottom <= 0:
        return
    masked_hm = heatmap[cy - top : cy + bottom, cx - left : cx + right]
    masked_g = g[radius - top : radius + bottom, radius - left : radius + right]
    np.maximum(masked_hm, masked_g, out=masked_hm)


class ADASMultiTaskDataset(Dataset):
    def __init__(
        self,
        dataset_dirs: list[Path] | Path,
        split: str = "train",
        input_hw: tuple[int, int] = (240, 320),
        augment: bool = False,
        num_det_classes: int = 4,
        det_stride: int = 8,
        max_samples: int | None = None,
    ):
        if isinstance(dataset_dirs, (str, Path)):
            dataset_dirs = [Path(dataset_dirs)]
        self.dataset_dirs = [Path(d) for d in dataset_dirs]
        self.split = split
        self.in_h, self.in_w = int(input_hw[0]), int(input_hw[1])
        self.augment = bool(augment)
        self.num_det_classes = int(num_det_classes)
        self.det_stride = int(det_stride)

        self.samples: list[tuple[Path, str]] = []
        for d in self.dataset_dirs:
            sp_file = d / "splits" / f"{split}.txt"
            if not sp_file.exists():
                continue
            for ln in sp_file.read_text(encoding="utf-8").splitlines():
                sid = ln.strip()
                if sid:
                    self.samples.append((d, sid))

        if max_samples is not None and max_samples > 0:
            self.samples = self.samples[:max_samples]

        # Pre-resized compact uint8 RAM cache (~380 KB/sample -> ~680 MB for 1800 samples; 15-20x faster epochs!)
        self._ram_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[bool]]] = {}
        self.enable_cache = len(self.samples) <= 4000

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augmentations(
        self,
        rgb: np.ndarray,
        road_m: np.ndarray,
        lane_m: np.ndarray,
        boxes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        rng = np.random.default_rng()

        # 1. Synchronized Horizontal Flip
        if rng.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
            road_m = np.ascontiguousarray(road_m[:, ::-1])
            lane_m = np.ascontiguousarray(lane_m[:, ::-1])
            if len(boxes) > 0:
                x1_old = boxes[:, 0].copy()
                x2_old = boxes[:, 2].copy()
                boxes[:, 0] = w - x2_old
                boxes[:, 2] = w - x1_old

        # 2. Synchronized Mild Affine Scale + Translation (strictly INTER_NEAREST for masks!)
        if rng.random() < 0.65:
            scale = float(rng.uniform(0.88, 1.14))
            tx = float(rng.uniform(-0.05, 0.05) * w)
            ty = float(rng.uniform(-0.04, 0.04) * h)
            cx, cy = w * 0.5, h * 0.5
            M = np.array(
                [[scale, 0.0, cx * (1 - scale) + tx], [0.0, scale, cy * (1 - scale) + ty]],
                dtype=np.float32,
            )
            rgb = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            road_m = cv2.warpAffine(road_m, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            lane_m = cv2.warpAffine(lane_m, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

            if len(boxes) > 0:
                boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + (cx * (1 - scale) + tx)
                boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + (cy * (1 - scale) + ty)
                boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, w)
                boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, h)
                bw = boxes[:, 2] - boxes[:, 0]
                bh = boxes[:, 3] - boxes[:, 1]
                boxes = boxes[(bw >= 2.0) & (bh >= 2.0)]

        # 3. Photometric Color Jitter & Random Shadow Polygon (RGB ONLY — never touches labels!)
        if rng.random() < 0.80:
            alpha = float(rng.uniform(0.78, 1.25))
            beta = float(rng.uniform(-22.0, 22.0))
            rgb_f = rgb.astype(np.float32) * alpha + beta
            gains = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
            rgb = np.clip(rgb_f * gains, 0, 255).astype(np.uint8)

        if rng.random() < 0.30:
            yy, xx = np.ogrid[:h, :w]
            a = float(rng.uniform(-1.0, 1.0))
            b_coef = float(rng.uniform(0.3, 1.2))
            c0 = float(rng.uniform(0.1, 0.9) * (w + h))
            band_w = float(rng.uniform(18.0, 65.0))
            sh_mask = np.abs(a * xx + b_coef * yy - c0) < band_w
            factor = float(rng.uniform(0.48, 0.78))
            rgb_sh = rgb.astype(np.float32)
            rgb_sh[sh_mask] *= factor
            rgb = np.clip(rgb_sh, 0, 255).astype(np.uint8)

        # 4. Sim-to-Real OV5647 Desaturation / Glare
        if rng.random() < 0.40:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[:, :, None].astype(np.float32)
            sat = float(rng.uniform(0.45, 0.88))
            rgb_mix = rgb.astype(np.float32) * sat + gray * (1.0 - sat)
            yy, xx = np.ogrid[:h, :w]
            gx = (xx - w * float(rng.uniform(0.35, 0.65))) / (w * 0.55)
            gy = (yy - h * float(rng.uniform(0.15, 0.35))) / (h * 0.55)
            glare = np.exp(-(gx * gx + gy * gy) * 1.8).astype(np.float32) * float(rng.uniform(10.0, 34.0))
            rgb = np.clip(rgb_mix + glare[:, :, None], 0, 255).astype(np.uint8)

        # 5. Peripheral Border / Bezel Occlusion
        if rng.random() < 0.16:
            side = int(rng.integers(0, 2))
            bw_px = int(rng.uniform(0.04, 0.13) * w)
            fill_val = int(rng.choice([int(rng.integers(8, 35)), int(rng.integers(205, 248))]))
            if side == 0:
                rgb[:, :bw_px] = fill_val
                road_m[:, :bw_px] = 0
                lane_m[:, :bw_px] = 0
                if len(boxes) > 0:
                    boxes[:, 0] = np.maximum(boxes[:, 0], float(bw_px))
            else:
                rgb[:, w - bw_px :] = fill_val
                road_m[:, w - bw_px :] = 0
                lane_m[:, w - bw_px :] = 0
                if len(boxes) > 0:
                    boxes[:, 2] = np.minimum(boxes[:, 2], float(w - bw_px))
            if len(boxes) > 0:
                keep_b = (boxes[:, 2] - boxes[:, 0] >= 2.0) & (boxes[:, 3] - boxes[:, 1] >= 2.0)
                boxes = boxes[keep_b]

        # 6. Screen-Capture Window Chrome (Top Windows Title Bar + Thin Frame Borders + Optional Cursor)
        if rng.random() < 0.24:
            bar_h = int(rng.integers(7, 14))
            bar_col = int(rng.integers(228, 250))
            border_col = int(rng.integers(195, 235))
            rgb[:bar_h, :] = bar_col
            rgb[bar_h : bar_h + 1, :] = border_col
            rgb[:, :1] = border_col
            rgb[:, w - 1 :] = border_col
            rgb[h - 1 :, :] = border_col
            road_m[:bar_h, :] = 0
            lane_m[:bar_h, :] = 0
            road_m[:, :1] = 0
            road_m[:, w - 1 :] = 0
            road_m[h - 1 :, :] = 0
            lane_m[:, :1] = 0
            lane_m[:, w - 1 :] = 0
            lane_m[h - 1 :, :] = 0
            if rng.random() < 0.6:
                cx_c = int(rng.integers(16, w - 16))
                cy_c = int(rng.integers(bar_h + 4, int(h * 0.55)))
                c_pts = np.array([[cx_c, cy_c], [cx_c, cy_c + 7], [cx_c + 5, cy_c + 5]], dtype=np.int32)
                cv2.fillPoly(rgb, [c_pts], (255, 255, 255))
            if len(boxes) > 0:
                boxes[:, 1] = np.maximum(boxes[:, 1], float(bar_h))
                keep_b = (boxes[:, 2] - boxes[:, 0] >= 2.0) & (boxes[:, 3] - boxes[:, 1] >= 2.0)
                boxes = boxes[keep_b]

        return rgb, road_m, lane_m, boxes

    def _load_resized_item(self, idx: int):
        if self.enable_cache and idx in self._ram_cache:
            rgb_c, rm_c, lm_c, bx_c, tv_c = self._ram_cache[idx]
            return rgb_c.copy(), rm_c.copy(), lm_c.copy(), bx_c.copy(), tv_c

        root, sid = self.samples[idx]
        bgr = cv2.imread(str(root / "images" / f"{sid}.jpg"), cv2.IMREAD_COLOR)
        if bgr is None:
            bgr = cv2.imread(str(root / "images" / f"{sid}.png"), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]

        rm_path = root / "masks_road" / f"{sid}.png"
        lm_path = root / "masks_lane" / f"{sid}.png"
        meta_path = root / "meta" / f"{sid}.json"
        det_path = root / "labels_det" / f"{sid}.txt"

        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        tv = meta.get("task_valid", {"road_seg": True, "lane_seg": True, "detection": True})
        tv_list = [bool(tv.get("road_seg", True)), bool(tv.get("lane_seg", True)), bool(tv.get("detection", True))]

        road_m = cv2.imread(str(rm_path), cv2.IMREAD_GRAYSCALE) if rm_path.exists() else np.full((orig_h, orig_w), 255, np.uint8)
        lane_m = cv2.imread(str(lm_path), cv2.IMREAD_GRAYSCALE) if lm_path.exists() else np.full((orig_h, orig_w), 255, np.uint8)

        rgb_in = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)
        road_in = cv2.resize(road_m, (self.in_w, self.in_h), interpolation=cv2.INTER_NEAREST)
        lane_in = _resize_lane_mask_preserve_thin(lane_m, self.in_w, self.in_h)

        boxes_list = []
        if det_path.exists():
            for ln in det_path.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) == 5:
                    cid = int(parts[0])
                    cx, cy, nw, nh = (float(v) for v in parts[1:])
                    x1 = (cx - nw * 0.5) * self.in_w
                    y1 = (cy - nh * 0.5) * self.in_h
                    x2 = (cx + nw * 0.5) * self.in_w
                    y2 = (cy + nh * 0.5) * self.in_h
                    if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0:
                        boxes_list.append([x1, y1, x2, y2, cid])
        boxes = np.array(boxes_list, dtype=np.float32) if boxes_list else np.empty((0, 5), dtype=np.float32)

        if self.enable_cache:
            self._ram_cache[idx] = (rgb_in, road_in, lane_in, boxes, tv_list)
            return rgb_in.copy(), road_in.copy(), lane_in.copy(), boxes.copy(), tv_list
        return rgb_in, road_in, lane_in, boxes, tv_list

    def __getitem__(self, idx: int) -> dict:
        _, sid = self.samples[idx]
        rgb_in, road_in, lane_in, boxes, tv_list = self._load_resized_item(idx)

        if self.augment:
            rgb_in, road_in, lane_in, boxes = self._apply_augmentations(rgb_in, road_in, lane_in, boxes)
            if len(boxes) > 0:
                boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, self.in_w - 1e-3)
                boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, self.in_h - 1e-3)
                bw = boxes[:, 2] - boxes[:, 0]
                bh = boxes[:, 3] - boxes[:, 1]
                boxes = boxes[(bw >= 2.0) & (bh >= 2.0)]

        h8, w8 = self.in_h // self.det_stride, self.in_w // self.det_stride
        gt_hm = np.zeros((self.num_det_classes, h8, w8), dtype=np.float32)
        gt_reg = np.zeros((4, h8, w8), dtype=np.float32)
        gt_reg_mask = np.zeros((h8, w8), dtype=np.float32)

        for x1, y1, x2, y2, cid_f in boxes:
            cid = int(cid_f)
            if not (0 <= cid < self.num_det_classes):
                continue
            cx_s = ((x1 + x2) * 0.5) / self.det_stride
            cy_s = ((y1 + y2) * 0.5) / self.det_stride
            bw_s = max(0.25, (x2 - x1) / self.det_stride)
            bh_s = max(0.25, (y2 - y1) / self.det_stride)
            ix = min(w8 - 1, max(0, int(cx_s)))
            iy = min(h8 - 1, max(0, int(cy_s)))
            radius = max(1, int(round(min(bw_s, bh_s) * 0.38)))
            draw_umich_gaussian(gt_hm[cid], (ix, iy), radius)
            gt_reg[0, iy, ix] = cx_s - ix
            gt_reg[1, iy, ix] = cy_s - iy
            gt_reg[2, iy, ix] = math.log(bw_s)
            gt_reg[3, iy, ix] = math.log(bh_s)
            gt_reg_mask[iy, ix] = 1.0

        img_tensor = (rgb_in.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_tensor = np.ascontiguousarray(img_tensor.transpose(2, 0, 1))

        max_b = 32
        padded_boxes = np.full((max_b, 5), -1.0, dtype=np.float32)
        if len(boxes) > 0:
            k = min(max_b, len(boxes))
            padded_boxes[:k] = boxes[:k]

        return {
            "sample_id": sid,
            "image": torch.from_numpy(img_tensor),
            "road_mask": torch.from_numpy(road_in.astype(np.int64)),
            "lane_mask": torch.from_numpy(lane_in.astype(np.int64)),
            "det_hm": torch.from_numpy(gt_hm),
            "det_reg": torch.from_numpy(gt_reg),
            "det_reg_mask": torch.from_numpy(gt_reg_mask),
            "gt_boxes": torch.from_numpy(padded_boxes),
            "task_valid": torch.tensor(tv_list, dtype=torch.bool),
        }
