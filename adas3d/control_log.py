"""jsonl log of every control frame sent to the ESP32: wall time, monotonic time, session id, sequence, command."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from . import clock


class ControlLog:
    """jsonl of every frame: wall time, monotonic time, direction, session id, seq."""

    def __init__(self, directory: Path | None):
        self.f = None
        self.path = None
        self._lock = threading.Lock()
        if directory is not None:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / f"control_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
            self.f = open(self.path, "a", encoding="utf-8")

    def write(self, rec: dict):
        if self.f is None:
            return
        rec = {"wall": round(time.time(), 3), "t": round(clock.now(), 4), **rec}
        with self._lock:
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()
            self.f = None
