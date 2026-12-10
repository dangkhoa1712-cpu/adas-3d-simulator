"""Per-run logging: JSONL telemetry/events, CSV ground-truth trajectory, result JSON."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

TRUTH_FIELDS = ["t", "ego_x", "ego_y", "ego_psi_deg", "ego_v", "steer_norm", "delta_deg", "lane",
                "offset_left", "offset_mid", "offset_right", "front_gap", "front_id", "collision",
                "out_of_road", "frozen", "heading_err_deg", "min_dist"]


class RunLog:
    def __init__(self, base: Path, case_id: str, meta: dict):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = Path(base) / f"{stamp}_{case_id}{'_FAKE' if meta.get('fake') else ''}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        self._tele = open(self.dir / "telemetry.jsonl", "w", encoding="utf-8")
        self._events = open(self.dir / "events.jsonl", "w", encoding="utf-8")
        self._truth_f = open(self.dir / "trajectory.csv", "w", newline="", encoding="utf-8")
        self._truth = csv.writer(self._truth_f)
        self._truth.writerow(TRUTH_FIELDS)
        self._last_flush = time.monotonic()
        self._truth_n = 0

    def telemetry(self, t_rel: float, t_abs: float, d: dict, fake: bool):
        self._tele.write(json.dumps({"t": round(t_rel, 4), "t_mono": round(t_abs, 4), "fake": fake, "esp": d},
                                    ensure_ascii=False) + "\n")
        self._maybe_flush()

    def event(self, e: dict):
        self._events.write(json.dumps(e, ensure_ascii=False) + "\n")
        self._maybe_flush()

    def truth(self, f: dict, steer_norm: float, delta_deg: float, frozen: bool):
        self._truth_n += 1
        if self._truth_n % 3:           # 60 Hz tick -> 20 Hz CSV
            return
        lo = f["lane_offset"]
        self._truth.writerow([round(f["t"], 3), round(f["ego_x"], 3), round(f["ego_y"], 3),
                              round(f["ego_psi"] * 57.29578, 2), round(f["ego_v"], 3), round(steer_norm, 3),
                              round(delta_deg, 2), f["lane"], round(lo.get(0, 0), 3), round(lo.get(1, 0), 3),
                              round(lo.get(2, 0), 3),
                              "" if f["front_gap"] is None else round(f["front_gap"], 2), f["front_id"] or "",
                              f["collision"] or "", int(f["out_of_road"]), int(frozen),
                              round(f.get("heading_err", 0.0) * 57.29578, 2),
                              "" if f.get("min_dist") is None else round(f["min_dist"], 2)])

    def _maybe_flush(self):
        if time.monotonic() - self._last_flush > 1.0:
            self.flush()

    def flush(self):
        for f in (self._tele, self._events, self._truth_f):
            f.flush()
        self._last_flush = time.monotonic()

    def write_json(self, name: str, data: dict):
        (self.dir / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def finish(self, result: dict):
        self.flush()
        for f in (self._tele, self._events, self._truth_f):
            f.close()
        (self.dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.dir
