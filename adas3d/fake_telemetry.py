"""FAKE ESP32 telemetry for testing the 3D scene without hardware.

Everything produced here is synthetic. The UI shows a permanent FAKE banner, logs carry
fake=true, and the scorer never returns PASS for fake data. The fake ESP does NOT model
ADAS logic; the operator drives its inputs by hand (monitor "Fake ESP" panel).
"""
from __future__ import annotations

import json
import random
import threading
import time

from . import clock
from .protocol import LinkStats, Telemetry, parse_usb_line

FAKE_FW = "FAKE-0"


class FakeEsp:
    def __init__(self, servo=(50, 90, 130), period_s=0.1):
        self.servo_l, self.servo_c, self.servo_r = servo
        self.period = period_s
        self._lock = threading.Lock()
        self.boot = random.getrandbits(31)
        self.seq = 0
        self.mode = "MANUAL"
        self.speed = 100
        self.drive = 0
        self.servo = self.servo_c
        self.servo_target = self.servo_c
        self.phase = "WAIT"
        self.signal = 0
        self.latched = False
        self.demo_enabled = True
        self.stop_reason = "BOOT"
        self.stop_until = 0.0
        self._latest: Telemetry | None = None
        self._stop = threading.Event()
        self._thread = None
        self._next = 0.0
        self.status = "FAKE"
        self.fake = True
        self.stats = LinkStats()

    # operator inputs --------------------------------------------------
    def set_drive(self, drive: int, speed: int | None = None):
        with self._lock:
            if self.latched and drive != 0:
                return
            self.drive = drive
            if speed is not None:
                self.speed = speed

    def set_servo(self, target: int):
        with self._lock:
            self.servo_target = max(self.servo_l, min(self.servo_r, int(target)))

    def do_stop(self):
        with self._lock:
            self.drive = 0
            self.servo_target = self.servo_c
            self.latched = True
            self.stop_reason = "STOP_CMD_FAKE"
            self.stop_until = clock.now() + 2.0

    def unlatch(self):
        with self._lock:
            self.latched = False

    # reader-compatible API --------------------------------------------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="fake-esp", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def latest(self):
        with self._lock:
            return self._latest

    def age_ms(self):
        t = self.latest()
        return None if t is None else (clock.now() - t.t_rx) * 1000.0

    def _run(self):
        last = time.monotonic()
        while not self._stop.is_set():
            time.sleep(0.01)
            now = time.monotonic()
            with self._lock:
                steps = int((now - last) / 0.01)      # servo slews 1 deg / 10 ms
                if steps:
                    last += steps * 0.01
                    d = self.servo_target - self.servo
                    self.servo += max(-steps, min(steps, d))
                if self._next <= now:
                    self._next = now + self.period
                    self.seq += 1
                    d = parse_usb_line(self._json(now))
                    if d is not None:
                        self._latest = Telemetry(d=d, t_rx=clock.now(), fake=True, n=self.seq)
                        self.stats.accepted += 1

    def _json(self, now):
        lit = now < self.stop_until
        d = {"mode": self.mode, "speed": self.speed, "drive": self.drive, "wheel": 0,
             "servo": self.servo, "servoTarget": self.servo_target,
             "rear": False, "left": False, "right": False, "hazard": False,
             "piOnline": False, "demoEnabled": self.demo_enabled,
             "demoStopLatched": self.latched, "manualIntent": 1 if self.drive else 0,
             "adasPhase": self.phase, "adasSignal": self.signal,
             "usbProto": 1, "seq": self.seq, "ms": int(now * 1000) & 0x7FFFFFFF,
             "boot": self.boot, "piAgeMs": -1, "assistAgeMs": -1, "assistCount": 0,
             "pwmPct": self.speed if self.drive else 0,
             "pwmDuty": int(self.speed * 2.55) if self.drive else 0,
             "ledL": lit, "ledR": lit, "stopReason": self.stop_reason, "fw": FAKE_FW}
        return json.dumps(d)
