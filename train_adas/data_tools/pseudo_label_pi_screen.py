"""Pseudo-label filtered Pi-camera-filming-the-screen images with the current model (self-training).

Output dataset layout matches training/dataset.py:
  images/<sid>.png (original), masks_road/<sid>.png & masks_lane/<sid>.png (320x240, 255 = ignore),
  labels_det/<sid>.txt (YOLO normalized), meta/<sid>.json (task_valid), splits/{train,val}.txt (by session).

Confidence rules
  road : mean softmax of (image, h-flip) ; label = argmax if p >= road_conf and both passes agree, else 255
  lane : bg if p_bg >= lane_bg_conf ; lane class if fg mass >= lane_fg_conf and the class holds
         >= lane_cls_conf of the fg mass and both passes agree on fg ; otherwise 255
  det  : boxes with score >= det_conf are labels ; any box in [det_low, det_conf) -> detection invalid
         classes in --absent-classes do not exist in the filmed scene (Test_adas_3D draws only car/truck):
         their detections are false positives and are dropped, so they become negatives
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.architectures import build_model  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def session_of(name: str) -> str:
    return "_".join(name.split("_")[:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "B1_pirep_small_320x240_v2" / "best.pt")
    ap.add_argument("--road-conf", type=float, default=0.85)
    ap.add_argument("--lane-bg-conf", type=float, default=0.90)
    ap.add_argument("--lane-fg-conf", type=float, default=0.60)
    ap.add_argument("--lane-cls-conf", type=float, default=0.65)
    ap.add_argument("--det-conf", type=float, default=0.50)
    ap.add_argument("--det-low", type=float, default=0.25)
    ap.add_argument("--absent-classes", type=str, default="2,3", help="cone,barrier are not in Test_adas_3D")
    ap.add_argument("--val-frac", type=float, default=0.15)
    args = ap.parse_args()

    from deployment.pi_adas_adapter import PiADASModelAdapter

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model("pirep_small")
    model.load_state_dict(st["model"] if "model" in st else st, strict=True)
    model.eval().to(dev)
    in_w, in_h = 320, 240
    absent_cls = [int(c) for c in args.absent_classes.split(",") if c.strip()]
    decoder = PiADASModelAdapter.__new__(PiADASModelAdapter)
    decoder.in_w, decoder.in_h = in_w, in_h

    if args.out.exists():
        shutil.rmtree(args.out)
    for sub in ("images", "masks_road", "masks_lane", "labels_det", "meta", "splits"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".png", ".jpg"))
    stats = defaultdict(float)
    sessions = defaultdict(list)
    with torch.no_grad():
        for i, p in enumerate(files):
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            x = (x - IMAGENET_MEAN) / IMAGENET_STD
            t = torch.from_numpy(x.transpose(2, 0, 1))[None].to(dev)
            out = model(torch.cat([t, torch.flip(t, dims=[3])]))

            def two(name):
                o = F.softmax(out[name].float(), dim=1)
                return o[0], torch.flip(o[1], dims=[2])

            r0, r1 = two("road_logits")
            rp = 0.5 * (r0 + r1)
            rconf, rcls = rp.max(0)
            road = rcls.clone()
            road[(rconf < args.road_conf) | (r0.argmax(0) != r1.argmax(0))] = 255

            l0, l1 = two("lane_logits")
            lp = 0.5 * (l0 + l1)
            fg = 1.0 - lp[0]
            fgc_p, fgc = lp[1:].max(0)
            lane = torch.full_like(rcls, 255)
            lane[lp[0] >= args.lane_bg_conf] = 0
            agree_fg = (l0[0] < 0.5) == (l1[0] < 0.5)
            ok_fg = (fg >= args.lane_fg_conf) & (fgc_p >= args.lane_cls_conf * fg) & agree_fg
            lane[ok_fg] = fgc[ok_fg] + 1

            # Detection (no TTA): same decode as the deployed adapter, at 320x240
            hm = torch.sigmoid(out["det_hm"][0:1].float())
            hmax = F.max_pool2d(hm, 3, stride=1, padding=1)
            boxes = decoder._decode_boxes(hm.cpu().numpy(), hmax.cpu().numpy(), out["det_reg"][0:1].float().cpu().numpy(),
                                          args.det_low, in_w, in_h)
            if len(boxes):
                absent = np.isin(boxes[:, 5].astype(int), absent_cls)
                stats["absent_fp"] += int(absent.sum())
                boxes = boxes[~absent]
            strong = boxes[boxes[:, 4] >= args.det_conf] if len(boxes) else boxes
            det_valid = not (len(boxes) and np.any(boxes[:, 4] < args.det_conf))

            sid = p.stem
            sessions[session_of(sid)].append(sid)
            shutil.copy2(p, args.out / "images" / f"{sid}{p.suffix.lower()}")
            cv2.imwrite(str(args.out / "masks_road" / f"{sid}.png"), road.cpu().numpy().astype(np.uint8))
            cv2.imwrite(str(args.out / "masks_lane" / f"{sid}.png"), lane.cpu().numpy().astype(np.uint8))
            lines = []
            for x1, y1, x2, y2, sc, c in strong:
                lines.append(f"{int(c)} {(x1 + x2) / 2 / in_w:.6f} {(y1 + y2) / 2 / in_h:.6f} {(x2 - x1) / in_w:.6f} {(y2 - y1) / in_h:.6f}")
            (args.out / "labels_det" / f"{sid}.txt").write_text("\n".join(lines), encoding="utf-8")
            h0, w0 = bgr.shape[:2]
            (args.out / "meta" / f"{sid}.json").write_text(json.dumps({
                "sample_id": sid, "source": "pi_ov5647_screen_pseudo", "dataset_version": "1.0",
                "session_id": session_of(sid), "image": {"width": w0, "height": h0, "channels": 3},
                "task_valid": {"road_seg": True, "lane_seg": True, "detection": bool(det_valid)},
                "pseudo_label": {"model": str(args.ckpt.relative_to(PROJECT_ROOT)), "n_boxes": int(len(strong)),
                                 "road_ignore": float((road == 255).float().mean()),
                                 "lane_ignore": float((lane == 255).float().mean())},
            }, indent=1), encoding="utf-8")
            stats["n"] += 1
            stats["road_ignore"] += float((road == 255).float().mean())
            stats["lane_ignore"] += float((lane == 255).float().mean())
            stats["lane_fg"] += float(((lane > 0) & (lane < 255)).float().mean())
            stats["boxes"] += len(strong)
            stats["det_invalid"] += 0 if det_valid else 1
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(files)}", flush=True)

    # Split by session (no leakage between near-identical consecutive frames)
    rng = np.random.default_rng(20261222)
    keys = sorted(sessions)
    rng.shuffle(keys)
    n_val_target = args.val_frac * stats["n"]
    val, acc = set(), 0
    for k in keys:
        if acc >= n_val_target:
            break
        val.add(k)
        acc += len(sessions[k])
    tr = [s for k in sorted(sessions) if k not in val for s in sessions[k]]
    va = [s for k in sorted(sessions) if k in val for s in sessions[k]]
    (args.out / "splits" / "train.txt").write_text("\n".join(tr), encoding="utf-8")
    (args.out / "splits" / "val.txt").write_text("\n".join(va), encoding="utf-8")
    (args.out / "splits" / "test.txt").write_text("\n".join(va), encoding="utf-8")
    n = stats["n"]
    summary = {"images": int(n), "train": len(tr), "val": len(va), "val_sessions": len(val),
               "road_ignore_mean": round(stats["road_ignore"] / n, 4), "lane_ignore_mean": round(stats["lane_ignore"] / n, 4),
               "lane_fg_mean": round(stats["lane_fg"] / n, 4), "boxes": int(stats["boxes"]),
               "det_invalid_images": int(stats["det_invalid"]), "absent_class_fp_dropped": int(stats["absent_fp"])}
    (args.out / "dataset_info.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
