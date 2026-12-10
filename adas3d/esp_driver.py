"""Translate the driver's controls into the exact commands the ESP32 phone page sends (rev54 sketch):

  hold throttle  -> [SPEED,n if the level changed] + DRIVE,F ; KEEP every 200 ms while held (ws_commander thread)
  release        -> DRIVE,S at once (stops KEEP)
  arrows         -> STEER,<wheel angle -90..90> while held (>= 30 ms apart), STEER,0 on release
  lane assist    -> MODE,AUTO / MODE,MANUAL ONLY. Never DRIVE,F: enabling assist cannot move the car
  STOP           -> STOP

Pure logic: `send` is any callable taking the command text. Knows nothing about the scene or the vehicle.
"""
from __future__ import annotations

from .drive_control import ControlOut

STEER_MAX_DEG = 90
STEER_PERIOD_S = 0.030


class EspDriver:
    def __init__(self, send):
        self.send = send
        self.reset()

    def reset(self):
        """New connection: forget everything that was sent before (nothing is replayed)."""
        self.held = False
        self.level_sent = None
        self.assist_sent = None
        self.steer_sent = 0
        self.t_steer = -1.0
        self.sent: list[str] = []

    def _tx(self, cmd: str):
        self.sent.append(cmd)
        self.send(cmd)

    def stop(self):
        self.held = False
        self.steer_sent = 0
        self._tx("STOP")

    def release_all(self):
        """Used before leaving laptop-drive mode / closing: throttle off first, wheels centred, then STOP."""
        if self.held:
            self.held = False
            self._tx("DRIVE,S")
        if self.steer_sent:
            self.steer_sent = 0
            self._tx("STEER,0")
        self._tx("STOP")

    def apply(self, out: ControlOut, now: float):
        # throttle
        if out.held and not self.held:
            if self.level_sent != out.throttle:
                self._tx(f"SPEED,{out.throttle}")
                self.level_sent = out.throttle
            self._tx("DRIVE,F")
            self.held = True
        elif not out.held and self.held:
            self.held = False
            self._tx("DRIVE,S")                       # release: stops at once, KEEP stops with it
        elif out.held and self.level_sent != out.throttle:
            self._tx(f"SPEED,{out.throttle}")
            self.level_sent = out.throttle
        # steering (angle from the hold time, like the phone page)
        ang = int(round(max(-1.0, min(1.0, out.steer)) * STEER_MAX_DEG))
        if ang != self.steer_sent and (ang == 0 or now - self.t_steer >= STEER_PERIOD_S):
            self._tx(f"STEER,{ang}")
            self.steer_sent = ang
            self.t_steer = now
        # lane assist switch: mode only
        if out.assist != self.assist_sent:
            if self.assist_sent is not None or out.assist:
                self._tx("MODE,AUTO" if out.assist else "MODE,MANUAL")
            self.assist_sent = out.assist
