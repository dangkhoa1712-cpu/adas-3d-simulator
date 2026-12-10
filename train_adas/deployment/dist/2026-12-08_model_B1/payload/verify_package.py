"""Check package integrity and run inference without camera or UART."""
import argparse
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hash-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        path = root / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f'HASH FAILED: {name}')
    print('SHA256 OK', flush=True)
    if args.hash_only:
        return
    import numpy as np
    import cv2
    import onnxruntime as ort
    from load_model import load_model
    model = load_model()
    frame = cv2.imread(str(root / 'sample.jpg'))
    if frame is None:
        raise SystemExit('Cannot read sample.jpg')
    (boxes, road, lane), timing = model.predict(frame, .4, .45)
    assert boxes.ndim == 2 and boxes.shape[1] == 6
    assert road.shape == lane.shape == frame.shape[:2]
    assert road.dtype == lane.dtype == np.uint8
    assert np.isfinite(boxes).all()
    result = model.annotate(frame, boxes, road, lane)
    assert result.shape == frame.shape
    print(f'MODEL OK: input={model.in_w}x{model.in_h}; objects={len(boxes)}')
    print(f'Runtime: numpy={np.__version__}, opencv={cv2.__version__}, ort={ort.__version__}')
    print(timing)
    print('VERIFIED. No camera, UART, motor or service was opened.')


if __name__ == '__main__':
    main()
