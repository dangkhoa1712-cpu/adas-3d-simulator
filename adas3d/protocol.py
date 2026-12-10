"""ESP32 USB telemetry parsing. Only well-formed one-line JSON objects are accepted.

Debug lines (e.g. "FWD PWM=255", "PI >> ASSIST,...") are ignored. Fields that the
firmware does not emit are simply absent (None): nothing is guessed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

# Fields present in the original demoProtocol=2 firmware state JSON.
CORE_FIELDS = ("mode", "speed", "drive", "wheel", "servo", "servoTarget", "rear", "left",
               "right", "hazard", "piOnline", "demoEnabled", "demoStopLatched",
               "manualIntent", "adasPhase", "adasSignal")
# Fields added by firmware/usb_telemetry patch (usbProto=1).
# Names after normalisation. V4 firmware sends bootId, pwmApplied (0..255), leftOutput/rightOutput,
# demoFirmware; the V2+USB-patch sends boot, pwmPct, ledL/ledR, usbProto, assistCount.
EXT_FIELDS = ("seq", "ms", "boot", "piAgeMs", "assistAgeMs", "pwmPct", "ledL", "ledR", "stopReason", "fw")

MODES = ("AUTO", "MANUAL")
PHASES = ("CLEAR", "SLOW93", "SLOW80", "LEFT", "RIGHT", "STOP", "WAIT")
MAX_LINE = 2048


def parse_usb_line(line: bytes | str) -> dict | None:
    """Return the telemetry dict, or None if the line is not valid telemetry."""
    if isinstance(line, bytes):
        if len(line) > MAX_LINE:
            return None
        try:
            line = line.decode("utf-8")
        except UnicodeDecodeError:
            return None
    line = line.strip()
    if not line.startswith("{") or not line.endswith("}") or len(line) > MAX_LINE:
        return None
    try:
        d = json.loads(line)
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("mode") not in MODES:
        return None
    for k in ("speed", "drive", "servo"):
        if not isinstance(d.get(k), (int, float)) or isinstance(d.get(k), bool):
            return None
    if d["drive"] not in (-1, 0, 1):
        return None
    ph = d.get("adasPhase")
    if ph is not None and ph not in PHASES:
        return None
    _normalize(d)
    return d


def _normalize(d: dict) -> None:
    """Add canonical aliases for V4 names. Never overwrites a field and never invents one."""
    if "bootId" in d and "boot" not in d:
        d["boot"] = d["bootId"]
    pa = d.get("pwmApplied")
    if isinstance(pa, (int, float)) and not isinstance(pa, bool) and "pwmPct" not in d:
        d["pwmDuty"] = int(pa)
        d["pwmPct"] = int(round(pa * 100 / 255))      # firmware: duty = map(speed%, 0..100 -> 0..255)
    for src, dst in (("leftOutput", "ledL"), ("rightOutput", "ledR")):
        if src in d and dst not in d:
            d[dst] = bool(d[src])
    if "demoFirmware" in d and "fw" not in d:
        d["fw"] = f"V{d['demoFirmware']}"


@dataclass
class Telemetry:
    d: dict
    t_rx: float                 # laptop monotonic time at USB receive
    fake: bool = False
    n: int = 0                  # receive index in this session

    def get(self, key, default=None):
        return self.d.get(key, default)

    @property
    def drive_input(self) -> int:
        """Propulsion input: drive=0 forces zero regardless of the retained 'speed'."""
        return int(self.d.get("drive", 0))

    @property
    def pwm_applied(self) -> int | None:
        """Applied PWM percent: the explicit field if the firmware has it, else derived
        from drive/speed (flagged as derived by the caller via has_ext)."""
        if "pwmPct" in self.d:
            return int(self.d["pwmPct"])
        return 0 if self.drive_input == 0 else int(self.d["speed"])

    @property
    def has_ext(self) -> bool:
        return self.d.get("usbProto") is not None or self.d.get("demoFirmware") is not None


@dataclass
class LinkStats:
    lines: int = 0
    accepted: int = 0
    rejected: int = 0
    seq_gaps: int = 0
    boot_changes: int = 0
    last_seq: int | None = None
    boot: int | None = None
    errors: list = field(default_factory=list)
