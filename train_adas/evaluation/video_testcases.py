"""Automated Video-Like Test Case Generator & Evaluator reproducing real Test_adas_3D video failure modes.

Generates 8 multi-frame sequential driving test cases (100 frames total, 960x702 matching 1126:824 window ratio)
with Dual-Pass Panda3D Ground Truth + 3D-projected Pixel-Exact Ego-Lane Ground Truth:
  - TC01_center_dash_gap:       Center lane with long dashed gaps (reproduces 80% ego-lane cutoff in seq_0765)
  - TC02_right_lane_cruising:   Rightmost lane on curved 3-lane road (reproduces triangle collapse in seq_0675 / f_04)
  - TC03_left_lane_curve:       Leftmost lane on left-curving 3-lane road (road_edge + dashed boundary)
  - TC04_lane_change_C2R2C:     Continuous 16-frame lane change Center -> Right -> Center (reproduces step jag peak_4_0780)
  - TC05_sharp_curve_horizon:   Strong S/bend curve ahead (reproduces missing far dashes & horizon hook in scan_0090 / f_02)
  - TC06_window_chrome_cursor:  Screen-captured window title bar ("ADAS camera view") + border + cursor overlay
  - TC07_multi_lane_vehicles:   Curved 3-lane road with ego-lane Car & adjacent-lane Truck (12m..48m)
  - TC08_cones_barrier_avoid:   Work-zone Cones & Barrier (9m..28m) with lane offset
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST3D_ROOT = PROJECT_ROOT.parent / "Test_adas_3D"
for p in (PROJECT_ROOT, TEST3D_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from adas3d.world import RoadSpec  # noqa: E402


def project_gt_ego_lane_mask(
    renderer,
    road: RoadSpec,
    ego_x: float,
    ego_y: float,
    road_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Project exact 3D boundaries of the lane enclosing (ego_x, ego_y) into a 2D pixel GT mask."""
    from panda3d.core import LPoint3f, LVecBase4f
    h, w = road_mask.shape
    lat_ego = (ego_x - road.center_x(ego_y)) * road.cos_theta(ego_y)
    # Determine enclosing lane index k in 0..road.lanes-1
    best_k = int(np.argmin([abs(lat_ego - road.lane_lateral(k)) for k in range(road.lanes)]))
    w_center = road.lane_lateral(best_k)
    w_left = w_center - road.lane_width * 0.5
    w_right = w_center + road.lane_width * 0.5

    cam = renderer.base.cam
    lens = renderer.base.camLens
    render = renderer.render
    mat = lens.getProjectionMat()

    left_pts = []
    right_pts = []
    for ds in np.concatenate([np.linspace(0.35, 15.0, 45), np.linspace(16.0, 155.0, 70)]):
        sy = ego_y + float(ds)
        cx = road.center_x(sy)
        ct = road.cos_theta(sy)
        xl_3d = cx + w_left / ct
        xr_3d = cx + w_right / ct

        p_l = cam.getRelativePoint(render, LPoint3f(xl_3d, sy, 0.012))
        p_r = cam.getRelativePoint(render, LPoint3f(xr_3d, sy, 0.012))
        if p_l.y <= 0.20 or p_r.y <= 0.20:
            continue
        vl = mat.xform(LVecBase4f(p_l.x, p_l.y, p_l.z, 1.0))
        vr = mat.xform(LVecBase4f(p_r.x, p_r.y, p_r.z, 1.0))
        if vl.w <= 1e-4 or vr.w <= 1e-4:
            continue
        px_l = (vl.x / vl.w * 0.5 + 0.5) * w
        py_l = (0.5 - vl.y / vl.w * 0.5) * h
        px_r = (vr.x / vr.w * 0.5 + 0.5) * w
        py_r = (0.5 - vr.y / vr.w * 0.5) * h
        left_pts.append([px_l, py_l])
        right_pts.append([px_r, py_r])

    poly_mask = np.zeros((h, w), dtype=np.uint8)
    if len(left_pts) >= 3:
        poly = np.vstack([np.array(left_pts), np.array(right_pts[::-1])])
        poly_i32 = np.rint(poly).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(poly_mask, [poly_i32], 1)

    gt_ego = ((poly_mask == 1) & (road_mask == 1)).astype(np.uint8)
    return gt_ego, best_k


def add_window_chrome_and_cursor(
    rgb: np.ndarray,
    road_mask: np.ndarray,
    lane_mask: np.ndarray,
    objects: list[dict],
    frame_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Simulate Windows 11 screen capture of `ADAS camera view` (title bar + border + moving mouse cursor)."""
    out = rgb.copy()
    rm = road_mask.copy()
    lm = lane_mask.copy()
    h, w = out.shape[:2]
    bar_h = max(24, int(round(h * 0.039)))  # ~32px on 824p, ~27px on 702p

    # White Windows title bar at top
    out[:bar_h, :] = (243, 243, 243)
    out[bar_h : bar_h + 1, :] = (210, 210, 210)
    # Green mini icon + "ADAS camera view" title + [- [] X] buttons
    cv2.rectangle(out, (8, 6), (20, bar_h - 6), (60, 155, 95), -1)
    cv2.putText(out, "ADAS camera view", (28, bar_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (95, 95, 95), 1, cv2.LINE_AA)
    for bx, sym in ((w - 95, "-"), (w - 60, "[]"), (w - 26, "X")):
        cv2.putText(out, sym, (bx, bar_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 110), 1, cv2.LINE_AA)

    # Left/right/bottom 2px window frame
    out[:, :2] = (215, 215, 215)
    out[:, w - 2 :] = (215, 215, 215)
    out[h - 2 :, :] = (215, 215, 215)

    rm[:bar_h, :] = 0
    lm[:bar_h, :] = 0
    rm[:, :2] = 0
    rm[:, w - 2 :] = 0
    lm[:, :2] = 0
    lm[:, w - 2 :] = 0

    # White arrow mouse cursor overlay
    cx = int(w * 0.78 + 35 * math.sin(frame_idx * 0.5))
    cy = int(h * 0.22 + 25 * math.cos(frame_idx * 0.4))
    cursor_pts = np.array([[cx, cy], [cx, cy + 18], [cx + 5, cy + 14], [cx + 12, cy + 14]], dtype=np.int32)
    cv2.fillPoly(out, [cursor_pts], (255, 255, 255))
    cv2.polylines(out, [cursor_pts], True, (40, 40, 40), 1, cv2.LINE_AA)

    clipped_objs = []
    for o in objects:
        x1, y1, x2, y2 = o["bbox_xyxy"]
        y1 = max(y1, bar_h)
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            o2 = dict(o)
            o2["bbox_xyxy"] = [x1, y1, x2, y2]
            clipped_objs.append(o2)
    return out, rm, lm, clipped_objs


def build_testcase_specs() -> list[dict]:
    """Define the 8 deterministic multi-frame video test cases."""
    base_cam = {
        "pos": [0.0, 0.60, 1.25],
        "hfov_deg": 70.0,
        "pitch_deg": -2.0,
        "yaw_deg": 0.0,
        "roll_deg": 0.0,
    }
    base_light = {"sun_hpr": [-35.0, -48.0, 0.0], "sun_intensity": 1.0, "ambient": 0.52, "fog_density": 0.0004}
    std_marks = {
        "edge_width_m": 0.15,
        "lane_width_m": 0.15,
        "brightness": 0.93,
        "dash_m": 3.0,
        "gap_m": 6.0,
        "lane_style": "dashed",
        "edge_style": "solid",
    }

    return [
        {
            "id": "TC01_center_dash_gap",
            "desc": "Center lane across long dashed gaps (seq_0765 80% cutoff regression)",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=None),
            "marks": {**std_marks, "dash_m": 2.8, "gap_m": 6.8},
            "light": base_light,
            "cam": base_cam,
            "n_frames": 12,
            "traj_fn": lambda i, r: (0.0, 12.0 + i * 1.45, 0.0),
            "obstacles": [],
            "window_chrome": False,
        },
        {
            "id": "TC02_right_lane_cruising",
            "desc": "Rightmost lane cruising on gentle curve (seq_0675 / f_04 triangle collapse regression)",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=(18.0, 150.0, 9.5)),
            "marks": std_marks,
            "light": base_light,
            "cam": base_cam,
            "n_frames": 12,
            "traj_fn": lambda i, r: (r.lane_lateral(2) + 0.12 * math.sin(i * 0.4), 10.0 + i * 3.2, 0.0),
            "obstacles": [],
            "window_chrome": False,
        },
        {
            "id": "TC03_left_lane_curve",
            "desc": "Leftmost lane cruising on left bend (road_edge + dashed divider symmetry)",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=(16.0, 145.0, -10.5)),
            "marks": std_marks,
            "light": base_light,
            "cam": base_cam,
            "n_frames": 12,
            "traj_fn": lambda i, r: (r.lane_lateral(0) - 0.10 * math.cos(i * 0.4), 10.0 + i * 3.2, 0.0),
            "obstacles": [],
            "window_chrome": False,
        },
        {
            "id": "TC04_lane_change_C2R2C",
            "desc": "Continuous lane change Center -> Right -> Center (peak_4_0780 step-jag regression)",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=340.0, shoulder=2.5, curve=(25.0, 160.0, 7.0)),
            "marks": std_marks,
            "light": base_light,
            "cam": base_cam,
            "n_frames": 16,
            "traj_fn": lambda i, r: (
                r.lane_lateral(1) + (r.lane_width * 0.95) * math.sin(math.pi * i / 15.0) ** 1.2,
                12.0 + i * 3.4,
                math.radians(3.8 * math.cos(math.pi * i / 15.0)),
            ),
            "obstacles": [],
            "window_chrome": False,
        },
        {
            "id": "TC05_sharp_curve_horizon",
            "desc": "Strong curve ahead testing distant curve dashes & horizon centerline smoothness (scan_0090 / f_02)",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=340.0, shoulder=2.5, curve=(15.0, 130.0, 14.5)),
            "marks": std_marks,
            "light": base_light,
            "cam": base_cam,
            "n_frames": 12,
            "traj_fn": lambda i, r: (r.lane_lateral(1), 8.0 + i * 3.5, 0.0),
            "obstacles": [],
            "window_chrome": False,
        },
        {
            "id": "TC06_window_chrome_cursor",
            "desc": "Screen-recorded window with white title bar, borders & cursor on curved 3-lane road",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=(18.0, 140.0, 11.5)),
            "marks": std_marks,
            "light": base_light,
            "cam": base_cam,
            "n_frames": 12,
            "traj_fn": lambda i, r: (r.lane_lateral(1) + 0.35 * math.sin(i * 0.35), 10.0 + i * 3.0, 0.0),
            "obstacles": [],
            "window_chrome": True,
        },
        {
            "id": "TC07_multi_lane_vehicles",
            "desc": "Curved 3-lane road with Car in ego lane (13..35m) & Truck in right lane (20..46m)",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=340.0, shoulder=2.5, curve=(20.0, 150.0, 10.0)),
            "marks": std_marks,
            "light": base_light,
            "cam": base_cam,
            "n_frames": 12,
            "traj_fn": lambda i, r: (r.lane_lateral(1), 10.0 + i * 2.2, 0.0),
            "obstacles": [
                {"instance_id": 1, "kind": "car", "lane": 1, "y": 46.0, "color_name": "blue"},
                {"instance_id": 2, "kind": "truck", "lane": 2, "y": 56.0, "color_name": "white"},
                {"instance_id": 3, "kind": "car", "lane": 0, "y": 64.0, "color_name": "red"},
            ],
            "window_chrome": True,
        },
        {
            "id": "TC08_cones_barrier_avoid",
            "desc": "Work-zone Cones + Barrier in center/right lane while ego shifts around them",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=(22.0, 150.0, -8.0)),
            "marks": std_marks,
            "light": base_light,
            "cam": base_cam,
            "n_frames": 12,
            "traj_fn": lambda i, r: (
                r.lane_lateral(1) - (i / 11.0) * r.lane_width * 0.85,
                10.0 + i * 1.8,
                math.radians(-2.5 * math.sin(math.pi * i / 11.0)),
            ),
            "obstacles": [
                {"instance_id": 1, "kind": "cone", "lane": 1, "y": 29.0, "lateral_m": -0.55},
                {"instance_id": 2, "kind": "cone", "lane": 1, "y": 32.5, "lateral_m": 0.45},
                {"instance_id": 3, "kind": "barrier", "lane": 1, "y": 36.0, "lateral_m": 0.0},
                {"instance_id": 4, "kind": "car", "lane": 2, "y": 44.0, "color_name": "silver"},
            ],
            "window_chrome": False,
        },
    ]


def generate_video_testcases(out_dir: Path, width: int = 960, height: int = 704) -> dict:
    """Render all 8 sequential video test cases and save images + exact GT masks/boxes."""
    from dataset_generator.renderer import DualPassRenderer, SimObstacleSpec
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("images", "masks_road", "masks_lane", "masks_ego_gt", "meta"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    renderer = DualPassRenderer(width=width, height=height)
    specs = build_testcase_specs()
    manifest = {"width": width, "height": height, "cases": []}

    try:
        for c_idx, sc in enumerate(specs):
            cid = sc["id"]
            road: RoadSpec = sc["road"]
            obs_list = []
            for od in sc["obstacles"]:
                ob = SimObstacleSpec(
                    instance_id=od["instance_id"],
                    kind=od["kind"],
                    lane=od["lane"],
                    ahead_m=0.0,
                    lateral_m=float(od.get("lateral_m", 0.0)),
                    color_name=od.get("color_name"),
                )
                ob.y = float(od["y"])
                obs_list.append(ob)

            renderer.setup_scenario(
                road_spec=road,
                marks_cfg=sc["marks"],
                obstacles=obs_list,
                lighting_cfg=sc["light"],
                asphalt_base=0.30,
                cast_shadows=True,
                seed=700 + c_idx * 17,
            )

            frame_ids = []
            for f_idx in range(sc["n_frames"]):
                lat_off, ego_y, d_psi = sc["traj_fn"](f_idx, road)
                ego_x = road.center_x(ego_y) + lat_off / road.cos_theta(ego_y)
                ego_psi = road.heading(ego_y) + d_psi

                cap = renderer.capture(ego_x=ego_x, ego_y=ego_y, ego_psi_rad=ego_psi, cam_cfg=sc["cam"])
                rgb = cap["rgb"]
                rm = cap["road_mask"]
                lm = cap["lane_mask"]
                objs = cap["objects"]

                gt_ego, true_lane_idx = project_gt_ego_lane_mask(renderer, road, ego_x, ego_y, rm)

                if sc["window_chrome"]:
                    rgb, rm, lm, objs = add_window_chrome_and_cursor(rgb, rm, lm, objs, f_idx)
                    gt_ego[: max(24, int(round(height * 0.039))), :] = 0

                fid = f"{cid}_f{f_idx:02d}"
                frame_ids.append(fid)
                cv2.imwrite(str(out_dir / "images" / f"{fid}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(out_dir / "masks_road" / f"{fid}.png"), rm)
                cv2.imwrite(str(out_dir / "masks_lane" / f"{fid}.png"), lm)
                cv2.imwrite(str(out_dir / "masks_ego_gt" / f"{fid}.png"), gt_ego)
                (out_dir / "meta" / f"{fid}.json").write_text(
                    json.dumps(
                        {
                            "case_id": cid,
                            "frame_idx": f_idx,
                            "true_lane_idx": true_lane_idx,
                            "ego_x": round(ego_x, 3),
                            "ego_y": round(ego_y, 3),
                            "objects": objs,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            manifest["cases"].append({"id": cid, "desc": sc["desc"], "frames": frame_ids})
            print(f"[Generated] {cid}: {len(frame_ids)} frames")
    finally:
        renderer.destroy()

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _box_iou_xyxy(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def transcode_h264(src_mp4: Path, dst_mp4: Path) -> bool:
    ffmpeg_candidates = [
        shutil.which("ffmpeg"),
        str(Path(sys.executable).resolve().parent / "ffmpeg.exe"),
        r"C:\Users\buida\AppData\Local\Programs\Python\Python312\Scripts\ffmpeg.exe",
    ]
    ffmpeg_bin = next((c for c in ffmpeg_candidates if c and Path(c).exists()), None)
    if not ffmpeg_bin:
        return False
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src_mp4),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True)
    return res.returncode == 0 and dst_mp4.exists()


def evaluate_on_video_testcases(
    onnx_path: Path,
    tc_dir: Path,
    vis_out_dir: Path | None = None,
    conf_thresh: float = 0.35,
    tag: str = "eval",
) -> dict:
    """Run sequential inference across all 8 video test cases and return quantitative diagnostics."""
    from deployment.pi_adas_adapter import PiADASModelAdapter
    manifest = json.loads((tc_dir / "manifest.json").read_text(encoding="utf-8"))
    adapter = PiADASModelAdapter(onnx_path, threads=4)
    if vis_out_dir is not None:
        vis_out_dir.mkdir(parents=True, exist_ok=True)

    case_reports = {}
    all_ego_ious = []
    all_reach_ok = []
    all_road_ious = []
    all_lane_f1s = []
    all_far_recalls = []
    all_center_jags = []
    total_gt_obj = 0
    total_tp_obj = 0
    total_fp_obj = 0

    for case in manifest["cases"]:
        cid = case["id"]
        adapter.reset_tracking()
        ego_ious, reach_oks, road_ious, lane_f1s, far_recs, jags = [], [], [], [], [], []
        c_gt, c_tp, c_fp = 0, 0, 0
        vis_frames = []

        for fid in case["frames"]:
            bgr = cv2.imread(str(tc_dir / "images" / f"{fid}.jpg"), cv2.IMREAD_COLOR)
            gt_road = cv2.imread(str(tc_dir / "masks_road" / f"{fid}.png"), cv2.IMREAD_GRAYSCALE)
            gt_lane = cv2.imread(str(tc_dir / "masks_lane" / f"{fid}.png"), cv2.IMREAD_GRAYSCALE)
            gt_ego = cv2.imread(str(tc_dir / "masks_ego_gt" / f"{fid}.png"), cv2.IMREAD_GRAYSCALE)
            meta = json.loads((tc_dir / "meta" / f"{fid}.json").read_text(encoding="utf-8"))
            h, w = bgr.shape[:2]

            (boxes, pred_road, pred_lane), _ = adapter.predict(bgr, confidence=conf_thresh)
            vis = adapter.annotate(bgr, boxes, pred_road, pred_lane)
            vis_frames.append(vis)

            # Reconstruct predicted ego mask from adapter.last_ego_lane_bounds
            pred_ego = np.zeros((h, w), dtype=np.uint8)
            centers_x = []
            for y_f, xl_f, xr_f in adapter.last_ego_lane_bounds:
                yi = int(round(float(y_f)))
                if not (0 <= yi < h):
                    continue
                xl = max(0, min(w - 1, int(round(float(xl_f)))))
                xr = max(0, min(w - 1, int(round(float(xr_f)))))
                if xr > xl:
                    pred_ego[yi, xl : xr + 1] = pred_road[yi, xl : xr + 1]
                    centers_x.append((yi, 0.5 * (float(xl_f) + float(xr_f))))

            # 1. Ego-lane IoU & vertical reach
            gt_ego_b = gt_ego > 0
            pr_ego_b = pred_ego > 0
            inter_e = int(np.count_nonzero(gt_ego_b & pr_ego_b))
            union_e = int(np.count_nonzero(gt_ego_b | pr_ego_b))
            ego_iou = inter_e / max(1, union_e)
            ego_ious.append(ego_iou)

            gt_ys = np.flatnonzero(gt_ego_b.any(axis=1))
            pr_ys = np.flatnonzero(pr_ego_b.any(axis=1))
            if len(gt_ys) > 10 and len(pr_ys) > 0:
                gt_span = float(gt_ys[-1] - gt_ys[0])
                pr_span = float(pr_ys[-1] - pr_ys[0])
                bot_gap = abs(float(gt_ys[-1] - pr_ys[-1])) / h
                reach_ok = (pr_span / max(1.0, gt_span) >= 0.84) and (bot_gap <= 0.015)
            else:
                reach_ok = False
            reach_oks.append(float(reach_ok))

            # 2. Centerline smoothness (max second-order jump across 6-px spaced rows)
            if len(centers_x) >= 6:
                centers_sorted = sorted(centers_x, key=lambda t: t[0])[::6]
                xs_c = np.array([t[1] for t in centers_sorted], dtype=np.float32)
                d2 = np.abs(np.diff(xs_c, n=2)) if len(xs_c) >= 3 else np.zeros(1)
                jag_px = float(d2.max()) if len(d2) else 0.0
            else:
                jag_px = 99.0
            jags.append(jag_px)

            # 3. Drivable road IoU
            gt_r = gt_road == 1
            pr_r = pred_road == 1
            road_ious.append(int(np.count_nonzero(gt_r & pr_r)) / max(1, int(np.count_nonzero(gt_r | pr_r))))

            # 4. Lane binary F1 + Distant (upper 45% of road span) lane recall
            gt_l = gt_lane > 0
            pr_l = pred_lane > 0
            # Dilate 2px tolerance for thin markings at high resolution (960x702)
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            pr_l_d = cv2.dilate(pr_l.astype(np.uint8), k3) > 0
            gt_l_d = cv2.dilate(gt_l.astype(np.uint8), k3) > 0
            rec_l = int(np.count_nonzero(gt_l & pr_l_d)) / max(1, int(np.count_nonzero(gt_l)))
            prec_l = int(np.count_nonzero(pr_l & gt_l_d)) / max(1, int(np.count_nonzero(pr_l)))
            lane_f1s.append(2 * rec_l * prec_l / max(1e-6, rec_l + prec_l))

            if len(gt_ys) > 10:
                y_far_cut = int(gt_ys[0] + 0.45 * (gt_ys[-1] - gt_ys[0]))
                gt_far = gt_l[:y_far_cut, :]
                pr_far = pr_l_d[:y_far_cut, :]
                if np.any(gt_far):
                    far_recs.append(int(np.count_nonzero(gt_far & pr_far)) / int(np.count_nonzero(gt_far)))

            # 5. Object Detection TP / FP (standard VOC/COCO same-class greedy matching sorted by confidence)
            gt_objs = [o for o in meta["objects"] if o.get("visible_pixels", 100) >= 45]
            matched_gt = set()
            order_det = np.argsort(-boxes[:, 4]) if len(boxes) else []
            for bi in order_det:
                bx = boxes[bi]
                p_box = bx[:4]
                p_cid = int(bx[5])
                best_iou, best_j = 0.0, -1
                for j, go in enumerate(gt_objs):
                    if j in matched_gt or int(go["class_id"]) != p_cid:
                        continue
                    iou_val = _box_iou_xyxy(p_box, go["bbox_xyxy"])
                    if iou_val > best_iou:
                        best_iou, best_j = iou_val, j
                if best_iou >= 0.45 and best_j >= 0:
                    matched_gt.add(best_j)
                    c_tp += 1
                else:
                    c_fp += 1
            c_gt += len(gt_objs)

        case_reports[cid] = {
            "ego_lane_iou": round(float(np.mean(ego_ious)), 4),
            "ego_full_reach_rate": round(float(np.mean(reach_oks)), 4),
            "max_centerline_jag_px": round(float(np.max(jags)), 2),
            "road_iou": round(float(np.mean(road_ious)), 4),
            "lane_f1": round(float(np.mean(lane_f1s)), 4),
            "far_lane_recall": round(float(np.mean(far_recs)) if far_recs else 1.0, 4),
            "det_gt": c_gt,
            "det_tp": c_tp,
            "det_fp": c_fp,
        }
        all_ego_ious.extend(ego_ious)
        all_reach_ok.extend(reach_oks)
        all_road_ious.extend(road_ious)
        all_lane_f1s.extend(lane_f1s)
        all_far_recalls.extend(far_recs)
        all_center_jags.extend(jags)
        total_gt_obj += c_gt
        total_tp_obj += c_tp
        total_fp_obj += c_fp

        if vis_out_dir is not None and vis_frames:
            # Save representative middle frame + H.264 mini-video
            mid_vis = vis_frames[len(vis_frames) // 2]
            cv2.imwrite(str(vis_out_dir / f"{cid}_{tag}.jpg"), mid_vis)
            tmp_mp4 = vis_out_dir / f"_{cid}_{tag}_raw.mp4"
            out_mp4 = vis_out_dir / f"{cid}_{tag}.mp4"
            vh, vw = vis_frames[0].shape[:2]
            vw_writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (vw, vh))
            for vf in vis_frames:
                vw_writer.write(vf)
            vw_writer.release()
            if transcode_h264(tmp_mp4, out_mp4):
                tmp_mp4.unlink(missing_ok=True)
            else:
                tmp_mp4.replace(out_mp4)

    summary = {
        "tag": tag,
        "model": str(onnx_path),
        "overall": {
            "ego_lane_iou": round(float(np.mean(all_ego_ious)), 4),
            "ego_full_reach_rate": round(float(np.mean(all_reach_ok)), 4),
            "max_centerline_jag_px": round(float(np.max(all_center_jags)), 2),
            "mean_centerline_jag_px": round(float(np.mean(all_center_jags)), 2),
            "road_iou": round(float(np.mean(all_road_ious)), 4),
            "lane_f1": round(float(np.mean(all_lane_f1s)), 4),
            "far_lane_recall": round(float(np.mean(all_far_recalls)), 4),
            "det_recall": round(total_tp_obj / max(1, total_gt_obj), 4),
            "det_precision": round(total_tp_obj / max(1, total_tp_obj + total_fp_obj), 4),
            "det_gt": total_gt_obj,
            "det_tp": total_tp_obj,
            "det_fp": total_fp_obj,
        },
        "cases": case_reports,
    }
    if vis_out_dir is not None:
        (vis_out_dir / f"report_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tc-dir", type=Path, default=PROJECT_ROOT / "datasets" / "video_testcases_v1")
    ap.add_argument("--model", type=Path, default=PROJECT_ROOT / "checkpoints" / "B1_pirep_small_320x240" / "B1_pirep_small_320x240_best.onnx")
    ap.add_argument("--vis-dir", type=Path, default=PROJECT_ROOT / "test_results" / "auto_testcases")
    ap.add_argument("--tag", type=str, default="before")
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if args.generate_only:
        generate_video_testcases(args.tc_dir)
        return
    if not args.eval_only and (args.regenerate or not (args.tc_dir / "manifest.json").exists()):
        subprocess.run(
            [sys.executable, "-m", "evaluation.video_testcases", "--generate-only", "--tc-dir", str(args.tc_dir)],
            check=True,
        )

    rep = evaluate_on_video_testcases(args.model, args.tc_dir, vis_out_dir=args.vis_dir, tag=args.tag)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
