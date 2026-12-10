"""Snapshot current model/adapter into a self-contained, hashed Pi bundle."""
from pathlib import Path
import hashlib
import shutil
import tarfile
import json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent
OUT = ROOT / 'deployment' / 'dist' / '2026-12-08_model_B1'
PAYLOAD = OUT / 'payload'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    PAYLOAD.mkdir(parents=True, exist_ok=True)
    files = {
        'model.onnx': ROOT / 'checkpoints/B1_pirep_small_320x240/B1_pirep_small_320x240_best.onnx',
        'pi_adas_adapter.py': ROOT / 'deployment/pi_adas_adapter.py',
        'ego_lane.py': ROOT / 'deployment/ego_lane.py',
        'pi4_hardware_benchmark.py': ROOT / 'benchmarks/pi4_hardware_benchmark.py',
    }
    for name in ('load_model.py', 'verify_package.py', 'monitor.py', 'KIEM_TRA.sh', 'README.md'):
        files[name] = SOURCE / name
    source_hashes = {}
    for name, source in files.items():
        before = digest(source)
        shutil.copy2(source, PAYLOAD / name)
        if digest(PAYLOAD / name) != before or digest(source) != before:
            raise RuntimeError(f'Source changed during packaging: {source}')
        source_hashes[str(source.relative_to(ROOT))] = before
    import cv2
    sample = cv2.imread(str(ROOT / 'test_images/image.png'))
    if sample is None:
        raise RuntimeError('Missing sample image')
    if not cv2.imwrite(str(PAYLOAD / 'sample.jpg'), sample):
        raise RuntimeError('Cannot write sample')
    (PAYLOAD / 'source_snapshot.json').write_text(json.dumps(source_hashes, indent=2), encoding='utf-8')
    version = ['ADAS model B1 20261208 (standalone staged package; NOT deployed)']
    for path in sorted(PAYLOAD.iterdir()):
        if path.name not in ('VERSION', 'SHA256SUMS') and path.is_file():
            version.append(f'{path.name} {digest(path)[:12]} {path.stat().st_size}')
    (PAYLOAD / 'VERSION').write_text('\n'.join(version) + '\n', encoding='utf-8')
    manifest = [f'{digest(p)}  {p.name}' for p in sorted(PAYLOAD.iterdir())
                if p.is_file() and p.name != 'SHA256SUMS']
    (PAYLOAD / 'SHA256SUMS').write_text('\n'.join(manifest) + '\n', encoding='ascii')
    archive = OUT / 'ADAS_MODEL_B1.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for path in sorted(PAYLOAD.iterdir()):
            if path.is_file():
                tar.add(path, arcname=path.name)
    for name in ('CHEP_MODEL.cmd', 'upload.ps1', 'README.md'):
        shutil.copy2(SOURCE / name, OUT / name)
    shutil.copy2(PAYLOAD / 'VERSION', OUT / 'VERSION')
    (OUT / 'ARCHIVE_SHA256.txt').write_text(digest(archive) + '\n', encoding='ascii')
    print(OUT)
    print(digest(archive))


if __name__ == '__main__':
    main()
