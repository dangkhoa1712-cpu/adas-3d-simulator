"""Quick single-image or batch-folder inference script for Task B ADAS ONNX models.

Usage:
    1. Drop images into `test_images/` and run:
       python infer_image.py
       (outputs automatically saved into `test_results/`)
    2. Or run on a single image:
       python infer_image.py --image path/to/photo.jpg --out result.jpg --conf 0.40 --show
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.pi_adas_adapter import DET_CLASS_NAMES, PiADASModelAdapter  # noqa: E402

DEFAULT_MODEL = PROJECT_ROOT / "checkpoints" / "B1_pirep_small_320x240_v3_pi" / "B1_pirep_small_320x240_v3_pi_best.onnx"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _transcode_to_vscode_h264(raw_mp4: Path, final_mp4: Path, audio_src: Path | None = None) -> bool:
    """Transcode OpenCV mp4v output to H.264 (yuv420p) and preserve original audio track when present."""
    candidates = [
        shutil.which("ffmpeg"),
        str(Path(sys.executable).resolve().parent / "ffmpeg.exe"),
        r"C:\Users\buida\AppData\Local\Programs\Python\Python312\Scripts\ffmpeg.exe",
    ]
    ffmpeg_bin = next((c for c in candidates if c and Path(c).exists()), None)
    if not ffmpeg_bin:
        return False
    def _run_ff(audio_args: list[str]) -> bool:
        cmd = [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(raw_mp4)]
        if audio_args:
            cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a?"]
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p"]
        cmd += audio_args
        cmd += ["-movflags", "+faststart", str(final_mp4)]
        r = subprocess.run(cmd, capture_output=True)
        return r.returncode == 0 and final_mp4.exists()

    if audio_src is not None and audio_src.exists():
        if _run_ff(["-c:a", "copy", "-shortest"]):
            return True
        if _run_ff(["-c:a", "aac", "-strict", "-2", "-b:a", "128k", "-shortest"]):
            return True
    return _run_ff([])


def run_on_video(adapter: PiADASModelAdapter, vid_path: Path, out_path: Path, conf: float):
    adapter.reset_tracking()
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        print(f"[SKIP] Cannot open video: {vid_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = out_path.parent / f".tmp_{out_path.stem}_mp4v.mp4"
    writer = None
    n = 0
    t_sum = 0.0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            (boxes, road_bin, lane_bin), timing = adapter.predict(bgr, confidence=conf)
            vis = adapter.annotate(bgr, boxes, road_bin, lane_bin)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(tmp_raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(vis)
            n += 1
            t_sum += timing["preprocess_ms"] + timing["inference_ms"] + timing["postprocess_ms"]
            if n % 100 == 0:
                print(f"  ... {n}/{total} frames", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if n:
        if _transcode_to_vscode_h264(tmp_raw, out_path, audio_src=vid_path):
            tmp_raw.unlink(missing_ok=True)
            codec_tag = "H.264 + Audio (mo truc tiep trong VS Code)"
        else:
            if out_path.exists():
                out_path.unlink()
            tmp_raw.replace(out_path)
            codec_tag = "mp4v"
        print(
            f"[OK] {vid_path.name} -> {out_path} [{codec_tag}] | {n} frames | avg {t_sum / n:.1f} ms/frame"
        )


def run_on_image(adapter: PiADASModelAdapter, img_path: Path, out_path: Path, conf: float, show: bool):
    adapter.reset_tracking()
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"[SKIP] Cannot read image: {img_path}")
        return

    (boxes, road_bin, lane_bin), timing = adapter.predict(bgr, confidence=conf)
    vis = adapter.annotate(bgr, boxes, road_bin, lane_bin)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)

    e2e = timing["preprocess_ms"] + timing["inference_ms"] + timing["postprocess_ms"]
    print(f"[OK] {img_path.name} -> {out_path} | {e2e:.1f}ms (infer={timing['inference_ms']:.1f}ms) | {len(boxes)} obj")
    for x1, y1, x2, y2, score, cid in boxes:
        cname = DET_CLASS_NAMES.get(int(cid), str(int(cid)))
        print(f"     - {cname}: score={score:.2f}, box=[{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")

    if show:
        cv2.imshow("ADAS Inference Result", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Run ADAS ONNX model on a single image or `test_images/` folder.")
    ap.add_argument("--image", type=Path, default=None, help="Single input image (if omitted, processes `test_images/`)")
    ap.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "test_images", help="Input folder for batch mode")
    ap.add_argument("--out", type=Path, default=None, help="Output file (single mode) or output folder (batch mode)")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to ONNX model")
    ap.add_argument("--conf", type=float, default=0.40, help="Detection confidence threshold")
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU threads")
    ap.add_argument("--show", action="store_true", help="Display result window (single image mode)")
    args = ap.parse_args()

    adapter = PiADASModelAdapter(args.model, threads=args.threads)

    if args.image is not None and args.image.suffix.lower() in VIDEO_EXTS:
        out_path = args.out or (PROJECT_ROOT / "test_results" / f"{args.image.stem}_out.mp4")
        run_on_video(adapter, args.image, out_path, args.conf)
    elif args.image is not None:
        out_path = args.out or (PROJECT_ROOT / "test_results" / f"{args.image.stem}_out.jpg")
        run_on_image(adapter, args.image, out_path, args.conf, args.show)
    else:
        in_dir = args.input_dir
        out_dir = args.out or (PROJECT_ROOT / "test_results")
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted([p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS])
        if not files:
            print(f"Chua co anh/video nao trong thu muc: {in_dir}")
            print("Hay keo tha anh (.jpg/.png) hoac video (.mp4) vao `test_images/` roi chay lai!")
            return
        print(f"Found {len(files)} file(s) in {in_dir} -> saving results to {out_dir}")
        for fp in files:
            if fp.suffix.lower() in VIDEO_EXTS:
                run_on_video(adapter, fp, out_dir / f"{fp.stem}_out.mp4", args.conf)
            else:
                run_on_image(adapter, fp, out_dir / f"{fp.stem}_out.jpg", args.conf, show=False)


if __name__ == "__main__":
    main()
