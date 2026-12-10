"""Load config.toml, apply defaults, validate."""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Firmware baseline values that must not be raised silently.
BASELINE_TIMEOUTS = {"assist_age_limit_ms": 300, "assist_timeout_ms": 400,
                     "manual_timeout_ms": 600, "keep_period_ms": 200}


class ConfigError(ValueError):
    pass


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "config" / "config.toml"
    with open(p, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_path"] = str(p)
    cfg["_warnings"] = validate(cfg)
    return cfg


def validate(cfg: dict) -> list[str]:
    warns: list[str] = []
    s = cfg["servo"]
    if not (0 <= s["left"] < s["center"] < s["right"] <= 180):
        raise ConfigError("servo needs 0 <= left < center < right <= 180")
    if cfg["servo"]["servo_high_turns"] not in ("left", "right"):
        raise ConfigError("servo.servo_high_turns must be 'left' or 'right'")
    if not cfg["servo"].get("steer_direction_verified", False):
        warns.append("Steering direction NOT verified: run scenario T_LR and set "
                     "servo.steer_direction_verified = true.")
    st = cfg["speed_table"]
    pts = sorted((int(k), float(v)) for k, v in st.items())
    if pts[0][0] != 0 or pts[0][1] != 0.0:
        raise ConfigError("speed_table must map PWM 0 -> 0.0")
    if any(b[1] < a[1] for a, b in zip(pts, pts[1:])):
        raise ConfigError("speed_table must be non-decreasing")
    for k, base in BASELINE_TIMEOUTS.items():
        v = cfg["timeouts"].get(k)
        if v != base:
            warns.append(f"timeouts.{k}={v} differs from firmware baseline {base}; "
                         "document and re-test, do not relax it to make a case pass.")
    if cfg["vehicle"]["steer_source"] not in ("servo", "wheel"):
        raise ConfigError("vehicle.steer_source must be 'servo' or 'wheel'")
    if cfg["usb"]["loss_timeout_ms"] <= 0:
        raise ConfigError("usb.loss_timeout_ms must be > 0")
    if cfg["usb"].get("stale_warn_ms", 250) >= cfg["usb"]["loss_timeout_ms"]:
        raise ConfigError("usb.stale_warn_ms must be smaller than usb.loss_timeout_ms")
    mk = cfg.get("markings", {})
    for k in ("edge_width_m", "lane_width_m", "dash_m", "gap_m"):
        if k in mk and not 0.02 <= float(mk[k]) <= 12.0:
            raise ConfigError(f"markings.{k} must be between 0.02 and 12 m")
    if "brightness" in mk and not 0.0 <= float(mk["brightness"]) <= 1.0:
        raise ConfigError("markings.brightness must be 0..1")
    for k in ("lane_style", "edge_style"):
        if k in mk and mk[k] not in ("dashed", "solid"):
            raise ConfigError(f"markings.{k} must be 'dashed' or 'solid'")
    dyn = cfg.get("dynamics")
    if dyn is not None and dyn.get("enabled", True):
        for k in ("steer_rate_deg_s",):
            if not float(dyn.get(k, 0)) > 0:
                raise ConfigError(f"dynamics.{k} must be > 0")
    return warns


def speed_points(cfg: dict) -> list[tuple[int, float]]:
    return sorted((int(k), float(v)) for k, v in cfg["speed_table"].items())


def deep_copy(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
