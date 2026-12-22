"""Score Pi-camera-filming-the-3D-screen images and flag the ones unusable for training.

Writes `<out_csv>` with one row per image: features + `keep` + `reason`.
Reasons: unreadable, too_small, too_dark, overexposed, blurry, not_sim_road (no road in the lower half:
code/chat/desktop windows, camera pointed away), duplicate (near-identical to the previous kept frame
of the same session, i.e. car standing still).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MODEL = PROJECT_ROOT / "checkpoints" / "B1_pirep_small_320x240_v2" / "B1_pirep_small_320x240_v2_best.onnx"


def session_of(name: str) -> str:
    return "_".join(name.split("_")[:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--dup-thresh", type=float, default=2.2, help="mean abs diff (0..255) on 64x48 gray thumb")
    args = ap.parse_args()

    from deployment.pi_adas_adapter import PiADASModelAdapter

    ad = PiADASModelAdapter(args.model, threads=4)
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    rows = []
    last_thumb: dict[str, np.ndarray] = {}
    for i, p in enumerate(files):
        r = {"image": p.name, "session": session_of(p.name), "keep": 0, "reason": ""}
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            r["reason"] = "unreadable"
            rows.append(r)
            continue
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (320, int(round(320 * h / w))), interpolation=cv2.INTER_AREA)
        r.update(
            w=w, h=h,
            mean=round(float(gray.mean()), 1),
            sat_frac=round(float((gray >= 250).mean()), 3),
            lapvar=round(float(cv2.Laplacian(small, cv2.CV_32F).var()), 1),
        )
        (boxes, road, lane), _ = ad.predict(bgr, confidence=0.40)
        lower = road[h // 2 :, :]
        r["road_lower"] = round(float((lower == 1).mean()), 3)
        r["lane_px"] = int(np.count_nonzero(lane[h // 2 :, :]))
        r["n_boxes"] = int(len(boxes))
        thumb = cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)

        if w < 300 or h < 200:
            r["reason"] = "too_small"
        elif r["mean"] < 35:
            r["reason"] = "too_dark"
        elif r["sat_frac"] > 0.35:
            r["reason"] = "overexposed"
        elif r["lapvar"] < 12:
            r["reason"] = "blurry"
        elif r["road_lower"] < 0.18:
            r["reason"] = "not_sim_road"
        else:
            prev = last_thumb.get(r["session"])
            if prev is not None and float(np.abs(prev - thumb).mean()) < args.dup_thresh:
                r["reason"] = "duplicate"
            else:
                r["keep"] = 1
                last_thumb[r["session"]] = thumb
        rows.append(r)
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(files)}", flush=True)

    keys = ["image", "session", "keep", "reason", "w", "h", "mean", "sat_frac", "lapvar", "road_lower", "lane_px", "n_boxes"]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in keys})
    from collections import Counter
    print("keep", sum(r["keep"] for r in rows), "of", len(rows), Counter(r["reason"] for r in rows if not r["keep"]))


if __name__ == "__main__":
    main()
