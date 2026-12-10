"""Load this package's model independently of the working directory."""
from pathlib import Path
from pi_adas_adapter import PiADASModelAdapter

MODEL_PATH = Path(__file__).resolve().parent / "model.onnx"


def load_model(threads=4):
    return PiADASModelAdapter(MODEL_PATH, threads=threads, spin=False)
