"""Label-free evaluation on held-out real Pi OV5647 sessions (camera filming the Test_adas_3D screen).

Uses the FULL frame sequence of each val session (kept frames + near-duplicates moved to _loai_bo/duplicate)
so temporal metrics are meaningful. No pseudo-label is used, so v2 (the labeler) gets no home advantage.

Metrics (per model):
  absent_fp_per_frame : cone/barrier boxes per frame (Test_adas_3D draws none -> every one is a false positive)
  veh_per_frame       : car/truck boxes per frame
  veh_flicker         : frames whose vehicle count differs from BOTH neighbours (isolated blink) / frames
  lane_observed       : EgoLaneTracker status == observed
  offset_jitter_p90   : 90th pct |offset_t - offset_{t-1}| (% lane width) on consecutive observed frames
  road_lower          : mean drivable fraction of the lower half
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def frame_key(name: str):
    parts = Path(name).stem.split("_")
    try:
        return int(parts[3])
    except (IndexError, ValueError):
        return 10**6


def collect_sequences(ds_dir: Path, raw_root: Path) -> dict[str, list[Path]]:
    val_ids = (ds_dir / "splits" / "val.txt").read_text(encoding="utf-8").split()
    sessions = sorted({"_".join(s.split("_")[:3]) for s in val_ids})
    pools = [raw_root / "ADAS_train_20261222" / "images", raw_root / "_loai_bo" / "duplicate"]
    seqs = {}
    for ses in sessions:
        files = [p for pool in pools for p in pool.glob(f"{ses}_*")]
        seqs[ses] = sorted(files, key=lambda p: frame_key(p.name))
    return seqs


def evaluate(model_path: Path, seqs: dict[str, list[Path]], conf: float) -> dict:
    from deployment.pi_adas_adapter import PiADASModelAdapter

    ad = PiADASModelAdapter(model_path, threads=4)
    tot = defaultdict(float)
    jit = []
    n = 0
    for ses, files in seqs.items():
        ad.reset_tracking()
        vcounts = []
        prev_off = None
        for p in files:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            h = bgr.shape[0]
            t0 = time.perf_counter()
            (boxes, road, lane), _ = ad.predict(bgr, confidence=conf)
            tot["ms"] += (time.perf_counter() - t0) * 1000
            ad.annotate(bgr, boxes, road, lane)
            cls = boxes[:, 5].astype(int) if len(boxes) else np.empty(0, int)
            tot["absent_fp"] += int(np.isin(cls, [2, 3]).sum())
            nv = int(np.isin(cls, [0, 1]).sum())
            tot["veh"] += nv
            vcounts.append(nv)
            tot["road_lower"] += float((road[h // 2 :] == 1).mean())
            obs = ad.last_ego_lane_status == "observed"
            tot["observed"] += obs
            off = ad.last_ego_offset_pct if obs else None
            if off is not None and prev_off is not None:
                jit.append(abs(off - prev_off))
            prev_off = off
            n += 1
        v = np.array(vcounts)
        if len(v) >= 3:
            blink = (v[1:-1] != v[:-2]) & (v[1:-1] != v[2:])
            tot["blink"] += int(blink.sum())
    return {
        "frames": n,
        "absent_fp_per_frame": round(tot["absent_fp"] / n, 4),
        "veh_per_frame": round(tot["veh"] / n, 4),
        "veh_flicker": round(tot["blink"] / n, 4),
        "lane_observed": round(tot["observed"] / n, 4),
        "offset_jitter_p90": round(float(np.percentile(jit, 90)), 2) if jit else None,
        "offset_jitter_median": round(float(np.median(jit)), 2) if jit else None,
        "road_lower": round(tot["road_lower"] / n, 4),
        "ms_per_frame": round(tot["ms"] / n, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path.onnx")
    ap.add_argument("--ds", type=Path, default=PROJECT_ROOT / "datasets" / "pi_screen_v1")
    ap.add_argument("--raw", type=Path, default=PROJECT_ROOT / "ADAS_train_20261222")
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    seqs = collect_sequences(args.ds, args.raw)
    print("val sessions", len(seqs), "frames", sum(len(v) for v in seqs.values()), flush=True)
    res = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        res[name] = evaluate(Path(path), seqs, args.conf)
        print(name, res[name], flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
