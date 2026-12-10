"""Dedicated Object Detection Stress Test & Per-Class/Distance Failure Audit (car, truck, cone, barrier).

Outputs visual diagnostics with explicit TP (Green), Missed FN (Red), and FP (Magenta) boxes
plus playable H.264 mini-videos in `test_results/object_stress_test/`.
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

CLASS_NAMES = {0: "car", 1: "truck", 2: "cone", 3: "barrier"}


def _iou(a, b) -> float:
    xx1, yy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    xx2, yy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _transcode_h264(raw_mp4: Path, out_mp4: Path) -> bool:
    candidates = [
        shutil.which("ffmpeg"),
        str(Path(sys.executable).resolve().parent / "ffmpeg.exe"),
        r"C:\Users\buida\AppData\Local\Programs\Python\Python312\Scripts\ffmpeg.exe",
    ]
    ffmpeg_bin = next((c for c in candidates if c and Path(c).exists()), None)
    if not ffmpeg_bin:
        return False
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(raw_mp4),
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ]
    return subprocess.run(cmd, capture_output=True).returncode == 0 and out_mp4.exists()


def generate_stress_cases(out_dir: Path, width: int = 960, height: int = 704):
    """Render 4 targeted hard-object scenarios (40 frames total) using DualPassRenderer."""
    from dataset_generator.renderer import DualPassRenderer, SimObstacleSpec

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("images", "meta"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    cam = {"pos": [0.0, 0.60, 1.25], "hfov_deg": 70.0, "pitch_deg": -2.0, "yaw_deg": 0.0, "roll_deg": 0.0}
    light = {"sun_hpr": [-35.0, -48.0, 0.0], "sun_intensity": 1.0, "ambient": 0.52, "fog_density": 0.0004}
    marks = {"edge_width_m": 0.15, "lane_width_m": 0.15, "brightness": 0.93, "dash_m": 3.0, "gap_m": 6.0, "lane_style": "dashed", "edge_style": "solid"}

    specs = [
        {
            "id": "OBJ01_distant_vehicles_40_65m",
            "desc": "Xe o to & xe tai o cu ly xa 38m..65m tren duong cong",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=(15.0, 150.0, 8.0)),
            "n_frames": 10,
            "traj": lambda i, r: (r.lane_lateral(1), 5.0 + i * 2.5, 0.0),
            "obstacles": [
                {"instance_id": 1, "kind": "car", "lane": 1, "y": 62.0, "color_name": "red"},
                {"instance_id": 2, "kind": "car", "lane": 0, "y": 68.0, "color_name": "silver"},
                {"instance_id": 3, "kind": "truck", "lane": 2, "y": 72.0, "color_name": "white"},
            ],
        },
        {
            "id": "OBJ02_tight_cone_cluster",
            "desc": "Cum 3 coc tieu xep sat nhau 8m..28m (kiem tra tach box coc tieu)",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=None),
            "n_frames": 10,
            "traj": lambda i, r: (r.lane_lateral(1), 6.0 + i * 1.9, 0.0),
            "obstacles": [
                {"instance_id": 1, "kind": "cone", "lane": 1, "y": 29.0, "lateral_m": -0.70},
                {"instance_id": 2, "kind": "cone", "lane": 1, "y": 31.5, "lateral_m": 0.0},
                {"instance_id": 3, "kind": "cone", "lane": 1, "y": 34.0, "lateral_m": 0.70},
                {"instance_id": 4, "kind": "cone", "lane": 2, "y": 36.0, "lateral_m": -0.35},
            ],
        },
        {
            "id": "OBJ03_occluded_barrier_cones",
            "desc": "Rao chan bi che khuat mot phan phia sau 2 coc tieu (10m..30m)",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=(18.0, 140.0, -6.5)),
            "n_frames": 10,
            "traj": lambda i, r: (r.lane_lateral(1) + 0.3 * math.sin(i * 0.4), 6.0 + i * 2.0, 0.0),
            "obstacles": [
                {"instance_id": 1, "kind": "cone", "lane": 1, "y": 28.5, "lateral_m": -0.45},
                {"instance_id": 2, "kind": "cone", "lane": 1, "y": 30.0, "lateral_m": 0.45},
                {"instance_id": 3, "kind": "barrier", "lane": 1, "y": 32.5, "lateral_m": 0.0},
                {"instance_id": 4, "kind": "barrier", "lane": 0, "y": 38.0, "lateral_m": 0.0},
            ],
        },
        {
            "id": "OBJ04_oblique_cutin_vehicles",
            "desc": "Xe o to/xe tai goc cheo 3/4 khi chuyen lan & vao cua",
            "road": RoadSpec(lanes=3, lane_width=3.5, length=320.0, shoulder=2.5, curve=(12.0, 130.0, -11.0)),
            "n_frames": 10,
            "traj": lambda i, r: (r.lane_lateral(1) - (i / 9.0) * r.lane_width * 0.85, 8.0 + i * 2.2, math.radians(-3.5)),
            "obstacles": [
                {"instance_id": 1, "kind": "car", "lane": 2, "y": 34.0, "heading_deg": -14.0, "color_name": "blue"},
                {"instance_id": 2, "kind": "truck", "lane": 1, "y": 46.0, "heading_deg": 8.0, "color_name": "white"},
                {"instance_id": 3, "kind": "car", "lane": 0, "y": 39.0, "heading_deg": 12.0, "color_name": "yellow"},
            ],
        },
    ]

    renderer = DualPassRenderer(width=width, height=height)
    manifest = {"cases": []}
    try:
        for idx, sc in enumerate(specs):
            road = sc["road"]
            obs_list = []
            for od in sc["obstacles"]:
                ob = SimObstacleSpec(
                    instance_id=od["instance_id"],
                    kind=od["kind"],
                    lane=od["lane"],
                    ahead_m=0.0,
                    lateral_m=float(od.get("lateral_m", 0.0)),
                    heading_deg=float(od.get("heading_deg", 0.0)),
                    color_name=od.get("color_name"),
                )
                ob.y = float(od["y"])
                obs_list.append(ob)
            renderer.setup_scenario(road, marks, obs_list, light, asphalt_base=0.30, cast_shadows=True, seed=900 + idx * 13)
            fids = []
            for fi in range(sc["n_frames"]):
                lat_off, ey, dpsi = sc["traj"](fi, road)
                ex = road.center_x(ey) + lat_off / road.cos_theta(ey)
                cap = renderer.capture(ex, ey, road.heading(ey) + dpsi, cam)
                fid = f"{sc['id']}_f{fi:02d}"
                fids.append(fid)
                cv2.imwrite(str(out_dir / "images" / f"{fid}.jpg"), cv2.cvtColor(cap["rgb"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out_dir / "meta" / f"{fid}.json").write_text(json.dumps({"objects": cap["objects"]}, indent=2), encoding="utf-8")
            manifest["cases"].append({"id": sc["id"], "desc": sc["desc"], "frames": fids})
            print(f"[Generated] {sc['id']} ({len(fids)} frames)")
    finally:
        renderer.destroy()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit_dataset(adapter, ds_dirs: list[Path], conf: float = 0.35) -> dict:
    """Per-class and per-distance Recall/Precision audit on holdout test splits."""
    stats_cls = {c: {"gt": 0, "tp": 0, "fp": 0} for c in CLASS_NAMES.values()}
    stats_dist = {"<15m": {"gt": 0, "tp": 0}, "15-35m": {"gt": 0, "tp": 0}, "35-65m": {"gt": 0, "tp": 0}}

    for root in ds_dirs:
        sp = root / "splits" / "test.txt"
        if not sp.exists():
            continue
        for sid in [s.strip() for s in sp.read_text(encoding="utf-8").splitlines() if s.strip()]:
            img_p = root / "images" / f"{sid}.jpg"
            meta_p = root / "meta" / f"{sid}.json"
            if not img_p.exists() or not meta_p.exists():
                continue
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            gt_objs = [o for o in meta.get("objects", []) if o.get("visible_pixels", 100) >= 45]
            (boxes, _, _), _ = adapter.predict(bgr, confidence=conf)

            matched = set()
            order = np.argsort(-boxes[:, 4]) if len(boxes) else []
            for bi in order:
                bx = boxes[bi]
                pcid = int(bx[5])
                cname = CLASS_NAMES[pcid]
                best_iou, best_j = 0.0, -1
                for j, go in enumerate(gt_objs):
                    if j in matched or int(go["class_id"]) != pcid:
                        continue
                    v = _iou(bx[:4], go["bbox_xyxy"])
                    if v > best_iou:
                        best_iou, best_j = v, j
                if best_iou >= 0.45 and best_j >= 0:
                    matched.add(best_j)
                    stats_cls[cname]["tp"] += 1
                else:
                    stats_cls[cname]["fp"] += 1

            for j, go in enumerate(gt_objs):
                cname = CLASS_NAMES[int(go["class_id"])]
                stats_cls[cname]["gt"] += 1
                d = float(go.get("sim_distance_m", 25.0))
                bucket = "<15m" if d < 15.0 else ("15-35m" if d < 35.0 else "35-65m")
                stats_dist[bucket]["gt"] += 1
                if j in matched:
                    stats_dist[bucket]["tp"] += 1

    out_cls = {}
    for c, d in stats_cls.items():
        rec = d["tp"] / max(1, d["gt"])
        prec = d["tp"] / max(1, d["tp"] + d["fp"])
        out_cls[c] = {**d, "recall": round(rec, 4), "precision": round(prec, 4)}
    out_dist = {k: {**v, "recall": round(v["tp"] / max(1, v["gt"]), 4)} for k, v in stats_dist.items()}
    return {"by_class": out_cls, "by_distance": out_dist}


def evaluate_stress_cases(adapter, stress_dir: Path, vis_dir: Path, conf: float = 0.35) -> dict:
    """Evaluate on 4 hard-object stress cases and render Green=TP, Red=Missed FN, Magenta=FP overlays."""
    manifest = json.loads((stress_dir / "manifest.json").read_text(encoding="utf-8"))
    vis_dir.mkdir(parents=True, exist_ok=True)
    case_out = {}
    grid_tiles = []

    for case in manifest["cases"]:
        cid = case["id"]
        c_gt, c_tp, c_fp = 0, 0, 0
        by_cls = {c: {"gt": 0, "tp": 0, "fp": 0} for c in CLASS_NAMES.values()}
        frames_vis = []

        for fid in case["frames"]:
            bgr = cv2.imread(str(stress_dir / "images" / f"{fid}.jpg"), cv2.IMREAD_COLOR)
            meta = json.loads((stress_dir / "meta" / f"{fid}.json").read_text(encoding="utf-8"))
            gt_objs = [o for o in meta.get("objects", []) if o.get("visible_pixels", 100) >= 45]
            (boxes, _, _), _ = adapter.predict(bgr, confidence=conf)

            vis = bgr.copy()
            matched_gt = set()
            order = np.argsort(-boxes[:, 4]) if len(boxes) else []
            for bi in order:
                bx = boxes[bi]
                x1, y1, x2, y2 = [int(round(v)) for v in bx[:4]]
                sc, pcid = float(bx[4]), int(bx[5])
                cname = CLASS_NAMES[pcid]
                best_iou, best_j = 0.0, -1
                for j, go in enumerate(gt_objs):
                    if j in matched_gt or int(go["class_id"]) != pcid:
                        continue
                    v = _iou(bx[:4], go["bbox_xyxy"])
                    if v > best_iou:
                        best_iou, best_j = v, j
                if best_iou >= 0.45 and best_j >= 0:
                    matched_gt.add(best_j)
                    c_tp += 1
                    by_cls[cname]["tp"] += 1
                    # GREEN = True Positive
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 230, 40), 2)
                    cv2.putText(vis, f"OK:{cname} {sc:.2f}", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 230, 40), 2, cv2.LINE_AA)
                else:
                    c_fp += 1
                    by_cls[cname]["fp"] += 1
                    # MAGENTA = False Positive
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 220), 2)
                    cv2.putText(vis, f"FP:{cname} {sc:.2f}", (x1, min(vis.shape[0] - 8, y2 + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 0, 220), 2, cv2.LINE_AA)

            for j, go in enumerate(gt_objs):
                cname = CLASS_NAMES[int(go["class_id"])]
                by_cls[cname]["gt"] += 1
                c_gt += 1
                if j not in matched_gt:
                    gx1, gy1, gx2, gy2 = [int(round(v)) for v in go["bbox_xyxy"]]
                    # RED = Missed Ground Truth (FN)
                    cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (30, 30, 255), 2)
                    cv2.putText(vis, f"MISS:{cname} ({go['sim_distance_m']:.0f}m)", (gx1, max(18, gy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 255), 2, cv2.LINE_AA)

            cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (20, 20, 20), -1)
            cv2.putText(vis, f"{cid} | Green=OK | Red=MISSED (FN) | Magenta=FP", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
            frames_vis.append(vis)

        case_out[cid] = {
            "desc": case["desc"],
            "gt": c_gt, "tp": c_tp, "fp": c_fp,
            "recall": round(c_tp / max(1, c_gt), 4),
            "precision": round(c_tp / max(1, c_tp + c_fp), 4),
            "by_class": {k: v for k, v in by_cls.items() if v["gt"] > 0 or v["fp"] > 0},
        }
        if frames_vis:
            mid = frames_vis[len(frames_vis) // 2]
            cv2.imwrite(str(vis_dir / f"{cid}.jpg"), mid)
            grid_tiles.append(cv2.resize(mid, (640, 470)))
            tmp = vis_dir / f"_{cid}_raw.mp4"
            out_mp4 = vis_dir / f"{cid}.mp4"
            vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (frames_vis[0].shape[1], frames_vis[0].shape[0]))
            for vf in frames_vis:
                vw.write(vf)
            vw.release()
            if _transcode_h264(tmp, out_mp4):
                tmp.unlink(missing_ok=True)
            else:
                tmp.replace(out_mp4)

    if len(grid_tiles) == 4:
        montage = np.vstack([np.hstack(grid_tiles[:2]), np.hstack(grid_tiles[2:])])
        cv2.imwrite(str(vis_dir / "TONG_HOP_VAT_THE_KHO.jpg"), montage)
    return case_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress-dir", type=Path, default=PROJECT_ROOT / "datasets" / "object_stress_v1")
    ap.add_argument("--vis-dir", type=Path, default=PROJECT_ROOT / "test_results" / "object_stress_test")
    ap.add_argument("--model", type=Path, default=PROJECT_ROOT / "checkpoints" / "B1_pirep_small_320x240_v2" / "B1_pirep_small_320x240_v2_best.onnx")
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    if args.generate_only:
        generate_stress_cases(args.stress_dir)
        return

    if not (args.stress_dir / "manifest.json").exists():
        subprocess.run([sys.executable, "-m", "evaluation.object_stress_test", "--generate-only", "--stress-dir", str(args.stress_dir)], check=True)

    from deployment.pi_adas_adapter import PiADASModelAdapter
    adapter = PiADASModelAdapter(args.model, threads=4)

    holdout_audit = audit_dataset(adapter, [PROJECT_ROOT / "datasets" / "synth_full_v1", PROJECT_ROOT / "datasets" / "synth_video_hard_v2"], conf=args.conf)
    stress_res = evaluate_stress_cases(adapter, args.stress_dir, args.vis_dir, conf=args.conf)

    report = {"model": str(args.model), "conf": args.conf, "holdout_test_audit": holdout_audit, "stress_cases": stress_res}
    (args.vis_dir / "object_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
