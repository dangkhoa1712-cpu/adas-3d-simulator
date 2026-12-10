"""Driver input model: throttle (hold), throttle level, steering arrows, lane-assist switch, STOP.

Pure logic, no Tk, no network, no scene knowledge. Time is passed in (`now`) so it is unit-testable.

Rules (laptop-drive mode, commands in esp_driver.py):
 * throttle is only ever non-zero while the driver physically holds it; release => 0 at once;
 * focus loss / link loss / app close / STOP clear every held input and demand a release + new press
   before throttle is accepted again (never replays an old command);
 * a quick tap on a steering arrow gives a small steer, holding grows it gradually to the limit,
   releasing returns the MANUAL steer to centre; manual steer always overrides assist (`steer_override`);
 * enabling assist does not change throttle.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ControlOut:
    throttle: int = 0             # 0..100 (% of level range). 0 unless `held`
    held: bool = False            # throttle control physically held (and armed)
    steer: float = 0.0            # -1 (left) .. +1 (right), manual request
    steer_override: bool = False  # driver is steering by hand -> assist must yield
    assist: bool = False          # "Hỗ trợ bám làn" switch
    stop: bool = False            # STOP requested since the last output (edge, consumed by the link)

    def key(self):
        return (self.throttle, self.held, round(self.steer, 3), self.steer_override, self.assist)


class DriveController:
    def __init__(self, cfg: dict | None = None):
        c = dict(level_default=60, level_min=20, level_max=100, steer_tap=0.20, steer_hold_delay_s=0.15,
                 steer_ramp_per_s=1.2, steer_limit=1.0, steer_return_per_s=4.0, key_repeat_guard_s=1.2)
        c.update((cfg or {}).get("control", {}))
        self.c = c
        self.level = int(c["level_default"])
        self.assist = False
        self._held = False            # throttle physically held AND accepted
        self._need_release = False    # a forced clear happened: release + press anew is required
        self._guard_until = 0.0
        self._steer = 0.0
        self._dir = 0                 # arrow currently held: -1 / 0 / +1
        self._dir_t = 0.0
        self._stop_edge = False
        self.notice = ""              # short human text for the UI ("Nhả ga rồi nhấn lại"...)
        self.events: list[tuple[float, str]] = []

    # ------------------------------------------------------------ throttle
    def _ev(self, now, text):
        self.events.append((now, text))
        self.events = self.events[-200:]

    def throttle_down(self, now: float, source: str = "mouse", link_ok: bool = True) -> bool:
        """Driver presses the throttle. Returns True if it became active."""
        if not link_ok:
            self.notice = "Chưa kết nối ESP32: không thể ga."
            return False
        if self._held:
            return True                              # key auto-repeat
        if self._need_release:
            if source == "key":
                # An auto-repeat of a key that was still down when we were cleared must not re-arm.
                # A genuine new press arrives after a pause with no key events.
                if now < self._guard_until:
                    self._guard_until = now + self.c["key_repeat_guard_s"]
                    self.notice = "Nhả ga rồi nhấn lại."
                    return False
            # mouse press is always a real new press
            self._need_release = False
        self._held = True
        self.notice = ""
        self._ev(now, "throttle_down")
        return True

    def throttle_up(self, now: float):
        """Driver releases the throttle: output throttle becomes 0 immediately."""
        if self._held:
            self._ev(now, "throttle_up")
        self._held = False
        if self._need_release:                       # the awaited release arrived
            self._need_release = False
            self.notice = ""

    def set_level(self, pct: float):
        self.level = int(max(self.c["level_min"], min(self.c["level_max"], round(pct))))

    # ------------------------------------------------------------ steering
    def steer_key(self, direction: int, down: bool, now: float):
        if down:
            if self._dir == direction:
                return                                # auto-repeat
            self._dir, self._dir_t = direction, now
            lim = self.c["steer_limit"]
            self._steer = direction * min(lim, self.c["steer_tap"])
        elif self._dir == direction:
            self._dir = 0

    def tick(self, dt: float, now: float):
        lim = self.c["steer_limit"]
        if self._dir:
            if now - self._dir_t >= self.c["steer_hold_delay_s"]:
                self._steer += self._dir * self.c["steer_ramp_per_s"] * dt
            self._steer = max(-lim, min(lim, self._steer))
        elif self._steer:
            step = self.c["steer_return_per_s"] * dt
            self._steer = 0.0 if abs(self._steer) <= step else self._steer - step * (1 if self._steer > 0 else -1)

    # ------------------------------------------------------------ assist / stop
    def set_assist(self, on: bool):
        self.assist = bool(on)                        # never touches throttle

    def stop(self, now: float, reason: str = "STOP"):
        """STOP: always allowed. Clears throttle/steering, demands release + new press."""
        self._clear(now, reason)
        self._stop_edge = True

    def _clear(self, now: float, reason: str):
        was = self._held
        self._held = False
        self._dir = 0
        self._steer = 0.0
        self._need_release = True
        self._guard_until = now + self.c["key_repeat_guard_s"]
        self.notice = f"{reason}: nhả ga rồi nhấn lại."
        self._ev(now, f"clear:{reason}" + (" (đang giữ ga)" if was else ""))

    def focus_lost(self, now: float):
        if self._held or self._dir or self._steer:
            self._clear(now, "Mất tiêu điểm cửa sổ")
            self._stop_edge = True                    # STOP if still connected
        else:
            self._need_release = True
            self._guard_until = now + self.c["key_repeat_guard_s"]

    def link_down(self, now: float, reason: str = "Mất kết nối ESP32"):
        self._clear(now, reason)                      # no STOP possible; the firmware stops the car on WebSocket disconnect

    def link_up(self, now: float):
        """New session: starts at throttle 0, nothing replayed, release + press anew required."""
        self._clear(now, "Kết nối lại")

    def close(self, now: float):
        self._clear(now, "Đóng ứng dụng")
        self._stop_edge = True

    # ------------------------------------------------------------ output
    @property
    def held(self) -> bool:
        return self._held

    @property
    def active(self) -> bool:
        return self._held or bool(self._dir) or abs(self._steer) > 0.01

    @property
    def need_release(self) -> bool:
        return self._need_release

    def output(self, consume_stop: bool = False) -> ControlOut:
        steering = bool(self._dir) or abs(self._steer) > 0.01
        o = ControlOut(throttle=self.level if self._held else 0, held=self._held, steer=round(self._steer, 4),
                       steer_override=steering, assist=self.assist, stop=self._stop_edge)
        if consume_stop:
            self._stop_edge = False
        return o

    def consume_stop(self) -> bool:
        s, self._stop_edge = self._stop_edge, False
        return s
