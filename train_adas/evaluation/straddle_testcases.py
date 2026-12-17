"""Straddle (đè vạch đứt) test cases: how the ego-lane tracker + detector behave when the car
drives ON a dashed divider between two lanes.

Scenarios (3-lane road, lane_width 3.5 m, divider between lane k and k+1 at lateral = lane_lateral(k) + 1.75):
  ST01_sweep_C2R_straight : slow lateral sweep center -> right across the divider (straight road)
  ST02_hold_divider_CR    : car parked ON the center/right divider (±0.15 m wobble), car + truck ahead
  ST03_sweep_R2C_curve    : sweep back right -> center on a curve with yaw
  ST04_hold_divider_LC_curve : hold on left/center divider on a curve, cone + car ahead
For each frame we project GT masks of all 3 lanes and report which lane the tracker picked,
its IoU with that lane, lane switches (flicker), width sanity, and detection TP/FP.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.video_testcases import (  # noqa: E402
    RoadSpec,
    _box_iou_xyxy,
    project_gt_ego_lane_mask,
    transcode_h264,
)

DEFAULT_MODEL = PROJECT_ROOT / "checkpoints" / "B1_pirep_small_320x240_v2" / "B1_pirep_small_320x240_v2_best.onnx"


def build_specs() -> list[dict]:
    cam = {"pos": [0.0, 0.60, 1.25], "hfov_deg": 70.0, "pitch_deg": -2.0, "yaw_deg": 0.0, "roll_deg": 0.0}
    light = {"sun_hpr": [-35.0, -48.0, 0.0], "sun_intensity": 1.0, "ambient": 0.52, "fog_density": 0.0004}
    marks = {"edge_width_m": 0.15, "lane_width_m": 0.15, "brightness": 0.93, "dash_m": 3.0, "gap_m": 6.0,
             "lane_style": "dashed", "edge_style": "solid"}
    return [
        {
            "id": "ST01_sweep_C2R_straight",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=None),
            "n_frames": 25,
            "traj_fn": lambda i, r: (r.lane_lateral(1) + r.lane_width * i / 24.0, 10.0 + i * 1.6, 0.0),
            "obstacles": [{"instance_id": 1, "kind": "car", "lane": 2, "y": 60.0, "color_name": "red"}],
        },
        {
            "id": "ST02_hold_divider_CR",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=None),
            "n_frames": 24,
            "traj_fn": lambda i, r: (r.lane_lateral(1) + 1.75 + 0.15 * math.sin(i * 0.5), 10.0 + i * 1.2, 0.0),
            "obstacles": [
                {"instance_id": 1, "kind": "car", "lane": 1, "y": 42.0, "color_name": "blue"},
                {"instance_id": 2, "kind": "truck", "lane": 2, "y": 52.0, "color_name": "white"},
            ],
        },
        {
            "id": "ST03_sweep_R2C_curve",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=340.0, shoulder=2.5, curve=(20.0, 150.0, 8.0)),
            "n_frames": 25,
            "traj_fn": lambda i, r: (
                r.lane_lateral(2) - r.lane_width * i / 24.0,
                10.0 + i * 2.0,
                math.radians(-2.5 * math.sin(math.pi * i / 24.0)),
            ),
            "obstacles": [{"instance_id": 1, "kind": "car", "lane": 1, "y": 70.0, "color_name": "silver"}],
        },
        {
            "id": "ST04_hold_divider_LC_curve",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=340.0, shoulder=2.5, curve=(18.0, 150.0, -9.0)),
            "n_frames": 24,
            "traj_fn": lambda i, r: (r.lane_lateral(0) + 1.75 + 0.12 * math.sin(i * 0.6), 10.0 + i * 1.4, 0.0),
            "obstacles": [
                {"instance_id": 1, "kind": "cone", "lane": 0, "y": 36.0, "lateral_m": 0.6},
                {"instance_id": 2, "kind": "car", "lane": 1, "y": 50.0, "color_name": "red"},
            ],
        },
    ]


def generate(out_dir: Path, width: int = 960, height: int = 704) -> dict:
    from dataset_generator.renderer import DualPassRenderer, SimObstacleSpec

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("images", "masks_lanes_gt", "meta"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    renderer = DualPassRenderer(width=width, height=height)
    manifest = {"width": width, "height": height, "cases": []}
    try:
        for c_idx, sc in enumerate(build_specs()):
            road: RoadSpec = sc["road"]
            obs = []
            for od in sc["obstacles"]:
                ob = SimObstacleSpec(instance_id=od["instance_id"], kind=od["kind"], lane=od["lane"], ahead_m=0.0,
                                     lateral_m=float(od.get("lateral_m", 0.0)), color_name=od.get("color_name"))
                ob.y = float(od["y"])
                obs.append(ob)
            specs_full = {
                "cam": {"pos": [0.0, 0.60, 1.25], "hfov_deg": 70.0, "pitch_deg": -2.0, "yaw_deg": 0.0, "roll_deg": 0.0},
            }
            renderer.setup_scenario(
                road_spec=road,
                marks_cfg={"edge_width_m": 0.15, "lane_width_m": 0.15, "brightness": 0.93, "dash_m": 3.0,
                           "gap_m": 6.0, "lane_style": "dashed", "edge_style": "solid"},
                obstacles=obs,
                lighting_cfg={"sun_hpr": [-35.0, -48.0, 0.0], "sun_intensity": 1.0, "ambient": 0.52,
                              "fog_density": 0.0004},
                asphalt_base=0.30,
                cast_shadows=True,
                seed=900 + c_idx * 13,
            )
            fids = []
            for f in range(sc["n_frames"]):
                lat, ego_y, dpsi = sc["traj_fn"](f, road)
                ego_x = road.center_x(ego_y) + lat / road.cos_theta(ego_y)
                cap = renderer.capture(ego_x=ego_x, ego_y=ego_y, ego_psi_rad=road.heading(ego_y) + dpsi,
                                       cam_cfg=specs_full["cam"])
                rm = cap["road_mask"]
                lane_masks = []
                for k in range(road.lanes):
                    fake_x = road.center_x(ego_y) + road.lane_lateral(k) / road.cos_theta(ego_y)
                    gt_k, _ = project_gt_ego_lane_mask(renderer, road, fake_x, ego_y, rm)
                    lane_masks.append(gt_k)
                stack = np.zeros(rm.shape, dtype=np.uint8)
                for k, m in enumerate(lane_masks):
                    stack[m > 0] = k + 1
                fid = f"{sc['id']}_f{f:02d}"
                fids.append(fid)
                cv2.imwrite(str(out_dir / "images" / f"{fid}.jpg"), cv2.cvtColor(cap["rgb"], cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(out_dir / "masks_lanes_gt" / f"{fid}.png"), stack)
                lat_rel = lat - road.lane_lateral(0)  # lateral from left-lane center
                (out_dir / "meta" / f"{fid}.json").write_text(json.dumps({
                    "case_id": sc["id"], "frame_idx": f, "lat_m": round(lat, 3),
                    "dividers_m": [round(road.lane_lateral(k) + road.lane_width / 2, 3) for k in range(road.lanes - 1)],
                    "objects": cap["objects"],
                }, indent=2), encoding="utf-8")
            manifest["cases"].append({"id": sc["id"], "frames": fids})
            print(f"[Generated] {sc['id']}: {len(fids)} frames", flush=True)
    finally:
        renderer.destroy()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def evaluate(onnx_path: Path, tc_dir: Path, vis_dir: Path, conf: float = 0.35) -> dict:
    from deployment.pi_adas_adapter import PiADASModelAdapter

    manifest = json.loads((tc_dir / "manifest.json").read_text(encoding="utf-8"))
    adapter = PiADASModelAdapter(onnx_path, threads=4)
    vis_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for case in manifest["cases"]:
        cid = case["id"]
        adapter.reset_tracking()
        rows, frames_vis = [], []
        gt_n = tp = fp = 0
        for fid in case["frames"]:
            bgr = cv2.imread(str(tc_dir / "images" / f"{fid}.jpg"))
            lanes_gt = cv2.imread(str(tc_dir / "masks_lanes_gt" / f"{fid}.png"), cv2.IMREAD_GRAYSCALE)
            meta = json.loads((tc_dir / "meta" / f"{fid}.json").read_text(encoding="utf-8"))
            h, w = bgr.shape[:2]
            (boxes, road, lane), _ = adapter.predict(bgr, confidence=conf)
            vis = adapter.annotate(bgr, boxes, road, lane)
            pred = np.zeros((h, w), dtype=bool)
            for y_f, xl, xr in adapter.last_ego_lane_bounds:
                yi = int(round(float(y_f)))
                if 0 <= yi < h:
                    a, b = max(0, int(round(float(xl)))), min(w - 1, int(round(float(xr))))
                    if b > a:
                        pred[yi, a:b + 1] = True
            ious = []
            for k in range(1, int(lanes_gt.max()) + 1):
                g = lanes_gt == k
                ious.append(np.count_nonzero(g & pred) / max(1, np.count_nonzero(g | pred)))
            best_k = int(np.argmax(ious)) if ious and max(ious) > 0 else -1
            lat = meta["lat_m"]
            dist_div = min(abs(lat - d) for d in meta["dividers_m"])
            # Lanes "allowed": the lane containing the car's center; within 0.50 m of a divider (intended hysteresis) either side is OK
            allowed = set()
            bounds = [-1e9] + meta["dividers_m"] + [1e9]
            for k in range(len(bounds) - 1):
                if bounds[k] - 0.50 <= lat <= bounds[k + 1] + 0.50:
                    allowed.add(k)
            ok = best_k in allowed and max(ious) >= 0.70
            rows.append({"fid": fid, "lat_m": lat, "dist_div_m": round(dist_div, 2), "status": adapter.last_ego_lane_status,
                         "lane_pick": best_k, "iou": round(max(ious) if ious else 0.0, 3),
                         "offset_pct": None if adapter.last_ego_offset_pct is None else round(adapter.last_ego_offset_pct, 1),
                         "ok": bool(ok)})
            gts = [o for o in meta["objects"] if o.get("visible_pixels", 100) >= 45]
            matched = set()
            for bi in (np.argsort(-boxes[:, 4]) if len(boxes) else []):
                bx = boxes[bi]
                best, bj = 0.0, -1
                for j, go in enumerate(gts):
                    if j in matched or int(go["class_id"]) != int(bx[5]):
                        continue
                    v = _box_iou_xyxy(bx[:4], go["bbox_xyxy"])
                    if v > best:
                        best, bj = v, j
                if best >= 0.45:
                    matched.add(bj)
                    tp += 1
                else:
                    fp += 1
            gt_n += len(gts)
            txt = f"lat={lat:+.2f}m div_dist={dist_div:.2f}m pick=L{best_k} IoU={rows[-1]['iou']:.2f} {'OK' if ok else 'BAD'}"
            cv2.putText(vis, txt, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, txt, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if ok else (0, 0, 255), 2, cv2.LINE_AA)
            frames_vis.append(vis)
            cv2.imwrite(str(vis_dir / f"{fid}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        picks = [r["lane_pick"] for r in rows]
        switches = sum(1 for a, b in zip(picks, picks[1:]) if a != b)
        report[cid] = {
            "frames": len(rows),
            "ok_rate": round(float(np.mean([r["ok"] for r in rows])), 3),
            "observed_rate": round(float(np.mean([r["status"] == "observed" for r in rows])), 3),
            "lane_switches": switches,
            "mean_iou": round(float(np.mean([r["iou"] for r in rows])), 3),
            "det_gt": gt_n, "det_tp": tp, "det_fp": fp,
            "rows": rows,
        }
        tmp = vis_dir / f"{cid}_raw.mp4"
        vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 4, (frames_vis[0].shape[1], frames_vis[0].shape[0]))
        for fr in frames_vis:
            vw.write(fr)
        vw.release()
        if transcode_h264(tmp, vis_dir / f"{cid}.mp4"):
            tmp.unlink(missing_ok=True)
    (vis_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=PROJECT_ROOT / "datasets" / "straddle_v1")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "test_results" / "straddle_test")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()
    if not args.skip_gen:
        generate(args.data)
    rep = evaluate(args.model, args.data, args.out)
    for cid, r in rep.items():
        print(f"{cid}: ok={r['ok_rate']:.0%} observed={r['observed_rate']:.0%} switches={r['lane_switches']} "
              f"IoU={r['mean_iou']:.3f} det TP/GT/FP={r['det_tp']}/{r['det_gt']}/{r['det_fp']}")
        for row in r["rows"]:
            print("   ", row["fid"][-3:], f"lat={row['lat_m']:+.2f}", f"dd={row['dist_div_m']:.2f}", row["status"][:3],
                  f"L{row['lane_pick']}", row["iou"], row["offset_pct"], "" if row["ok"] else "<-- BAD")


if __name__ == "__main__":
    main()
