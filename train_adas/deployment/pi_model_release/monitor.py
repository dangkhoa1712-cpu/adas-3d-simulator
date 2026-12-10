"""Preview model output only. Does not import serial or a vehicle planner."""
import argparse
from pathlib import Path
import sys
import time

import cv2
from load_model import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path)
    parser.add_argument('--out', type=Path, default=Path('preview.jpg'))
    parser.add_argument('--camera-bundle', type=Path,
                        help='Directory containing the existing vision_core.py on Pi')
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.seconds <= 600:
        parser.error('--seconds must be in (0, 600]')
    if bool(args.image) == bool(args.camera_bundle):
        parser.error('Choose exactly one of --image or --camera-bundle')
    model = load_model(args.threads)
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise SystemExit(f'Cannot read {args.image}')
        pred, _ = model.predict(frame, .4, .45)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.out), model.annotate(frame, *pred)):
            raise SystemExit('Cannot write preview')
        print(args.out.resolve())
        return
    bundle = args.camera_bundle.resolve()
    if not (bundle / 'vision_core.py').is_file():
        parser.error('camera-bundle must contain vision_core.py')
    sys.path.insert(0, str(bundle))
    import vision_core
    source = vision_core.camera_frames('picamera')
    end = time.monotonic() + args.seconds
    try:
        for frame in source:
            if time.monotonic() >= end:
                break
            pred, _ = model.predict(frame, .4, .45)
            cv2.imshow('PiRep model preview - no UART', model.annotate(frame, *pred))
            if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                break
    finally:
        source.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
