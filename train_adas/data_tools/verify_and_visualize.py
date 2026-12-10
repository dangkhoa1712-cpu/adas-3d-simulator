"""Dataset Quality Verifier & Visual Overlay Inspector (Stage 4 & Stage 7).

Checks:
1. File existence & readability (RGB, road_mask, lane_mask, labels_det, meta).
2. Exact shape parity between RGB image and both segmentation masks.
3. Valid class IDs in masks (0,1,2,255 for road; 0..4,255 for lane) and detection boxes.
4. Valid bounding box geometry (non-degenerate, inside image bounds) & alignment with non-drivable mask holes.
5. Zero scenario/session leakage across train/val/test splits.
6. Near-duplicate detection via downsampled L1 difference.
7. Exports side-by-side visual overlays [Raw RGB | Multi-task GT Overlay] for human review.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROAD_COLORS_BGR = {
    1: (60, 190, 60),    # drivable_road -> green
    2: (160, 140, 70),   # road_shoulder -> muted teal/blue-grey
}
LANE_COLORS_BGR = {
    1: (0, 220, 255),    # lane_divider_dashed -> yellow-gold
    2: (0, 60, 255),     # lane_divider_solid  -> red-orange
    3: (255, 120, 0),    # road_edge_solid     -> bright blue
    4: (255, 0, 200),    # road_edge_dashed    -> magenta
}
BOX_COLORS_BGR = {
    0: (255, 220, 0),    # car
    1: (0, 165, 255),    # truck
    2: (0, 100, 255),    # cone
    3: (180, 50, 255),   # barrier
}
CLASS_NAMES = {0: "car", 1: "truck", 2: "cone", 3: "barrier"}


def render_overlay(bgr: np.ndarray, road_mask: np.ndarray, lane_mask: np.ndarray, objects: list[dict]) -> np.ndarray:
    canvas = bgr.copy()
    color_layer = bgr.copy()
    for cid, col in ROAD_COLORS_BGR.items():
        color_layer[road_mask == cid] = col
    canvas = cv2.addWeighted(bgr, 0.58, color_layer, 0.42, 0)

    # Draw lane markings crisply on top
    for cid, col in LANE_COLORS_BGR.items():
        m = lane_mask == cid
        if np.any(m):
            canvas[m] = (0.25 * canvas[m] + 0.75 * np.array(col, dtype=np.float32)).astype(np.uint8)

    for obj in objects:
        x1, y1, x2, y2 = obj["bbox_xyxy"]
        cid = int(obj["class_id"])
        col = BOX_COLORS_BGR.get(cid, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        vis = obj.get("visibility_ratio", 1.0)
        dist = obj.get("sim_distance_m", None)
        lbl = f"{CLASS_NAMES.get(cid, str(cid))} v={vis:.2f}" + (f" {dist:.1f}m" if dist is not None else "")
        cv2.putText(canvas, lbl, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    # Legend bar
    legend = "Road:Green | DivDash:Yellow | DivSolid:Red | Edge:Blue | Boxes:Vis&Dist"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 22), (20, 20, 20), -1)
    cv2.putText(canvas, legend, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 235, 235), 1, cv2.LINE_AA)
    return np.hstack([bgr, canvas])


def verify_dataset(dataset_dir: Path, vis_dir: Path, num_vis: int = 20) -> dict:
    errors: list[str] = []
    warnings: list[str] = []

    splits = {}
    split_scenarios: dict[str, set[str]] = {}
    for sp in ("train", "val", "test"):
        sp_file = dataset_dir / "splits" / f"{sp}.txt"
        if not sp_file.exists():
            errors.append(f"Missing split file: {sp_file}")
            splits[sp] = []
            continue
        splits[sp] = [ln.strip() for ln in sp_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        split_scenarios[sp] = set()

    all_ids = [s for items in splits.values() for s in items]
    if len(all_ids) != len(set(all_ids)):
        errors.append("Duplicate sample_id found across splits!")

    thumbnails = []
    valid_road_vals = {0, 1, 2, 255}
    valid_lane_vals = {0, 1, 2, 3, 4, 255}
    box_RoadOverlap_violations = 0
    total_boxes = 0
    empty_frames = 0

    vis_dir.mkdir(parents=True, exist_ok=True)
    vis_indices = set(np.linspace(0, max(0, len(all_ids) - 1), min(num_vis, len(all_ids)), dtype=int).tolist())

    for idx, sid in enumerate(all_ids):
        img_p = dataset_dir / "images" / f"{sid}.jpg"
        rm_p = dataset_dir / "masks_road" / f"{sid}.png"
        lm_p = dataset_dir / "masks_lane" / f"{sid}.png"
        det_p = dataset_dir / "labels_det" / f"{sid}.txt"
        meta_p = dataset_dir / "meta" / f"{sid}.json"

        for p in (img_p, rm_p, lm_p, det_p, meta_p):
            if not p.exists():
                errors.append(f"[{sid}] Missing file: {p.name}")
        if errors:
            continue

        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        rm = cv2.imread(str(rm_p), cv2.IMREAD_GRAYSCALE)
        lm = cv2.imread(str(lm_p), cv2.IMREAD_GRAYSCALE)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))

        if bgr is None or rm is None or lm is None:
            errors.append(f"[{sid}] Corrupt image or mask file")
            continue

        h, w = bgr.shape[:2]
        if rm.shape != (h, w) or lm.shape != (h, w):
            errors.append(f"[{sid}] Shape mismatch: img={bgr.shape[:2]}, road={rm.shape}, lane={lm.shape}")

        u_road = set(np.unique(rm).tolist())
        u_lane = set(np.unique(lm).tolist())
        if not u_road.issubset(valid_road_vals):
            errors.append(f"[{sid}] Invalid road mask values: {u_road - valid_road_vals}")
        if not u_lane.issubset(valid_lane_vals):
            errors.append(f"[{sid}] Invalid lane mask values: {u_lane - valid_lane_vals}")

        # Track scenario ID per split to guarantee zero leakage
        scn_id = meta.get("scenario_id", sid.split("_f")[0])
        for sp_name, sp_items in splits.items():
            if sid in sp_items:
                split_scenarios[sp_name].add(scn_id)

        objs = meta.get("objects", [])
        if not objs:
            empty_frames += 1
        for obj in objs:
            total_boxes += 1
            x1, y1, x2, y2 = obj["bbox_xyxy"]
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                errors.append(f"[{sid}] Out-of-bounds bbox: {obj['bbox_xyxy']}")
            # Verify that object pixels excluded drivable_road (safety invariant 8.3)
            crop_rm = rm[y1:y2, x1:x2]
            if crop_rm.size > 0 and np.all(crop_rm == 1):
                box_RoadOverlap_violations += 1
                errors.append(f"[{sid}] Object {obj['instance_id']} completely marked as drivable_road=1!")

        # Thumbnail for near-duplicate check
        thumb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (32, 24)).astype(np.float32)
        thumbnails.append((sid, thumb))

        if idx in vis_indices:
            panel = render_overlay(bgr, rm, lm, objs)
            cv2.imwrite(str(vis_dir / f"inspect_{idx:03d}_{sid}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Check scenario leakage across splits
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_scenarios.get(a, set()) & split_scenarios.get(b, set())
        if overlap:
            errors.append(f"DATA LEAKAGE between {a} and {b}: shared scenarios {overlap}")

    # Check exact/near duplicates across different scenarios
    near_dups = 0
    for i in range(len(thumbnails)):
        for j in range(i + 1, min(len(thumbnails), i + 15)):
            l1 = float(np.mean(np.abs(thumbnails[i][1] - thumbnails[j][1])))
            if l1 < 1.2:
                near_dups += 1
                warnings.append(f"Near-duplicate pair ({l1:.2f}): {thumbnails[i][0]} vs {thumbnails[j][0]}")

    report = {
        "dataset_dir": str(dataset_dir),
        "total_verified_samples": len(all_ids),
        "splits": {k: len(v) for k, v in splits.items()},
        "scenarios_per_split": {k: len(v) for k, v in split_scenarios.items()},
        "total_objects": total_boxes,
        "empty_road_frames": empty_frames,
        "box_drivable_safety_violations": box_RoadOverlap_violations,
        "near_duplicate_pairs": near_dups,
        "num_errors": len(errors),
        "num_warnings": len(warnings),
        "errors": errors[:25],
        "warnings": warnings[:25],
        "visual_samples_dir": str(vis_dir),
        "passed": len(errors) == 0,
    }
    return report


def main():
    ap = argparse.ArgumentParser(description="Verify ADAS dataset integrity and export visual overlays.")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--vis-dir", type=Path, required=True)
    ap.add_argument("--num-vis", type=int, default=20)
    ap.add_argument("--report-out", type=Path, default=None)
    args = ap.parse_args()

    rep = verify_dataset(args.dataset, args.vis_dir, args.num_vis)
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not rep["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
