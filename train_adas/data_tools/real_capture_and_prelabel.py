"""Tools for Real OV5647 Data Ingestion, Session Splitting & Pre-labeling Export (Stage 5 & 7).

Features:
1. Ingest raw camera images or videos from Raspberry Pi runs into the unified dataset schema,
   preserving session boundaries so frames from the same run never leak across train/test.
2. Lock a dedicated real-world evaluation set (`datasets/real_eval_locked`) that is strictly
   excluded from training and hyperparameter tuning, and requires independent human verification.
3. Optional pre-label draft export for Label Studio / CVAT using an ONNX model (flagged as draft,
   NEVER trusted directly as ground truth).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def ingest_real_media(
    source_path: Path,
    output_dataset: Path,
    session_name: str,
    every_n_frames: int = 5,
    split: str = "train",
    is_locked_eval: bool = False,
) -> dict:
    """Extract clean frames from a folder of images or a video file into unified schema."""
    for sub in ("images", "masks_road", "masks_lane", "labels_det", "meta", "splits"):
        (output_dataset / sub).mkdir(parents=True, exist_ok=True)

    frames_saved = []
    if source_path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        files = sorted([p for p in source_path.rglob("*") if p.suffix.lower() in exts])
        for idx, fp in enumerate(files):
            if idx % max(1, every_n_frames) != 0:
                continue
            bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            sid = f"real_{session_name}_f{idx:05d}"
            _save_unlabeled_real_sample(output_dataset, sid, session_name, idx, bgr, str(fp), is_locked_eval)
            frames_saved.append(sid)
    elif source_path.is_file():
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {source_path}")
        idx = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % max(1, every_n_frames) == 0:
                    sid = f"real_{session_name}_f{idx:05d}"
                    _save_unlabeled_real_sample(output_dataset, sid, session_name, idx, bgr, str(source_path), is_locked_eval)
                    frames_saved.append(sid)
                idx += 1
        finally:
            cap.release()
    else:
        raise FileNotFoundError(f"Source not found: {source_path}")

    sp_file = output_dataset / "splits" / f"{'test' if is_locked_eval else split}.txt"
    existing = set(sp_file.read_text(encoding="utf-8").splitlines()) if sp_file.exists() else set()
    merged = sorted(existing | set(frames_saved))
    sp_file.write_text("\n".join([x for x in merged if x]) + "\n", encoding="utf-8")

    return {
        "session_name": session_name,
        "ingested_samples": len(frames_saved),
        "output_dataset": str(output_dataset),
        "split": "test" if is_locked_eval else split,
        "locked_for_evaluation_only": is_locked_eval,
    }


def _save_unlabeled_real_sample(
    out_root: Path,
    sample_id: str,
    session_name: str,
    frame_idx: int,
    bgr: np.ndarray,
    origin_ref: str,
    is_locked_eval: bool,
):
    h, w = bgr.shape[:2]
    cv2.imwrite(str(out_root / "images" / f"{sample_id}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    # Fill masks with 255 (ignore_index) until human-labeled, NEVER 0 (background)!
    ignore_mask = np.full((h, w), 255, dtype=np.uint8)
    cv2.imwrite(str(out_root / "masks_road" / f"{sample_id}.png"), ignore_mask)
    cv2.imwrite(str(out_root / "masks_lane" / f"{sample_id}.png"), ignore_mask)
    (out_root / "labels_det" / f"{sample_id}.txt").write_text("", encoding="utf-8")

    meta = {
        "sample_id": sample_id,
        "source": "real_ov5647",
        "dataset_version": "1.0",
        "scenario_id": session_name,
        "session_id": session_name,
        "frame_index": frame_idx,
        "origin_path": origin_ref,
        "ingested_at": datetime.now().isoformat(timespec="seconds"),
        "locked_eval_only": is_locked_eval,
        "annotation_status": "unlabeled_pending_human_review",
        "image": {"width": w, "height": h, "channels": 3},
        # Masked-loss flags: all false until explicitly annotated and verified!
        "task_valid": {
            "road_seg": False,
            "lane_seg": False,
            "detection": False,
        },
        "objects": [],
    }
    (out_root / "meta" / f"{sample_id}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def export_label_studio_manifest(dataset_dir: Path, out_json: Path):
    """Create a Label Studio local-files import manifest for human annotation."""
    tasks = []
    for img_p in sorted((dataset_dir / "images").glob("*.jpg")):
        tasks.append(
            {
                "data": {
                    "image": str(img_p.resolve()),
                    "sample_id": img_p.stem,
                }
            }
        )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(tasks)


def main():
    ap = argparse.ArgumentParser(description="Ingest raw OV5647 camera images/videos into unified schema.")
    ap.add_argument("--source", type=Path, required=True, help="Raw image folder or video file")
    ap.add_argument("--out", type=Path, required=True, help="Target dataset folder")
    ap.add_argument("--session", type=str, required=True, help="Unique run/session identifier")
    ap.add_argument("--every", type=int, default=5, help="Sample every N frames")
    ap.add_argument("--split", choices=["train", "val", "test"], default="train")
    ap.add_argument("--locked-eval", action="store_true", help="Mark strictly as locked real-world test set")
    ap.add_argument("--export-label-studio", type=Path, default=None)
    args = ap.parse_args()

    res = ingest_real_media(args.source, args.out, args.session, args.every, args.split, args.locked_eval)
    if args.export_label_studio:
        res["label_studio_tasks"] = export_label_studio_manifest(args.out, args.export_label_studio)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
