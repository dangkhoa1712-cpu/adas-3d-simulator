"""MOCK ESP32-S3 (rev54 sketch semantics) for tests / `--mock`: WebSocket command server + USB-style telemetry source.

Mirrors only what the app depends on (checked against ADAS_GiuLan_TrucTiep.ino processCommand/webSocketEvent):
  * DRIVE,F is leased: it needs KEEP (or a new DRIVE,F) within MANUAL_TIMEOUT (600 ms) or the car stops (DRIVER_TIMEOUT);
  * DRIVE,S releases at once;  STOP stops + centres;  a WebSocket DISCONNECT stops the car (WS_DISCONNECT);
  * MODE,AUTO / MODE,MANUAL = lane-assist switch only (never moves the car);
  * STEER,<-90..90> sets the wheel; SPEED,<n> sets the PWM percent.
Not the real firmware. Test hooks: `phase` (adasPhase from the Pi, STOP blocks motion), `assist_angle`, `frozen`.
"""
from __future__ import annotations

import asyncio
import json
import random
import threading
import time

from . import clock
from .protocol import LinkStats, Telemetry, parse_usb_line

MANUAL_TIMEOUT_S = 0.6


class MockEspCar:
    def __init__(self, servo=(50, 90, 130), servo_high_turns="left", period_s=0.1):
        self.servo_l, self.servo_c, self.servo_r = servo
        self.high_turns = servo_high_turns
        self.period = period_s
        self.boot = random.getrandbits(31)
        self.seq = 0
        self.mode = "MANUAL"
        self.speed = 100
        self.drive = 0
        self.wheel = 0
        self.servo = float(self.servo_c)
        self.servo_target = float(self.servo_c)
        self.lease = None                 # time of the last DRIVE,F / KEEP
        self.stop_reason = "BOOT"
        self.phase = "CLEAR"              # test hook: what the Pi would report
        self.assist_angle = 0             # test hook: lane-assist wheel angle when mode == AUTO
        self.phase_stop_latched = False
        self.commands: list[tuple[float, str]] = []     # every command received (laptop side evidence)
        self.connections = 0
        self.disconnects = 0
        self.t_next = 0.0
        self.t_servo = 0.0
        self._t0 = None
        self._latest: Telemetry | None = None
        self._lock = threading.Lock()
        self.status = "MOCK"
        self.fake = True
        self.stats = LinkStats()
        self.frozen = False               # test hook: stop producing telemetry (USB lost)

    # ---- reader-compatible API
    def start(self):
        pass

    def stop(self):
        pass

    def latest(self):
        with self._lock:
            return self._latest

    def age_ms(self):
        t = self.latest()
        return None if t is None else (clock.now() - t.t_rx) * 1000.0

    # ---- WebSocket side
    def on_connect(self, now):
        self.connections += 1

    def on_disconnect(self, now):
        self.disconnects += 1
        self._halt("WS_DISCONNECT")

    def _halt(self, reason):
        self.drive = 0
        self.lease = None
        self.wheel = 0
        self.servo_target = float(self.servo_c)
        self.stop_reason = reason

    def on_command(self, text: str, now: float):
        self.commands.append((now, text.strip()))
        p = [x.strip() for x in text.strip().split(",")]
        name = p[0].upper()
        arg = p[1].upper() if len(p) > 1 else ""
        if name == "DRIVE":
            if arg == "F":
                if self.phase != "STOP" and not self.phase_stop_latched:
                    self.drive, self.lease = 1, now
                    self.stop_reason = "NONE"
            else:
                self.drive, self.lease = 0, None
                self.phase_stop_latched = False        # releasing the pedal is the "release" half of release+press
                self.stop_reason = "DRIVE_RELEASED"
        elif name == "KEEP":
            if self.drive:
                self.lease = now
        elif name == "STOP":
            self._halt("COMMAND_STOP")
        elif name == "MODE":
            self.mode = "AUTO" if arg == "AUTO" else "MANUAL"
        elif name == "SPEED":
            try:
                self.speed = max(0, min(100, int(arg)))
            except ValueError:
                pass
        elif name == "STEER":
            try:
                self.wheel = max(-90, min(90, int(arg)))
            except ValueError:
                return
            self._steer_to(self.wheel)

    def _steer_to(self, wheel: float):
        # firmware: wheel < 0 is left; STEERING_REVERSED=true/false only decides which servo end that is
        sign = 1.0 if self.high_turns == "left" else -1.0       # wheel + (right) -> servo below centre when high=left
        n = max(-90.0, min(90.0, wheel)) / 90.0
        self.servo_target = self.servo_c - sign * n * (self.servo_r - self.servo_c)

    # ---- simulation step
    def step(self, now: float):
        if self._t0 is None:
            self._t0 = now
        if self.phase == "STOP" and self.drive:
            self.drive = 0
            self.phase_stop_latched = True
            self.stop_reason = "ADAS_STOP"
        if self.drive and self.lease is not None and now - self.lease > MANUAL_TIMEOUT_S:
            self.drive, self.lease = 0, None
            self.stop_reason = "DRIVER_TIMEOUT"
        if self.mode == "AUTO" and self.wheel == 0 and self.phase in ("CLEAR", "SLOW93", "SLOW80"):
            self._steer_to(self.assist_angle)
        if self.t_servo == 0.0:
            self.t_servo = now
        n = int((now - self.t_servo) / 0.01)
        if n:
            self.t_servo += n * 0.01
            d = self.servo_target - self.servo
            self.servo += max(-n, min(n, d))
        if now >= self.t_next and not self.frozen:
            self.t_next = now + self.period
            self.seq += 1
            d = parse_usb_line(json.dumps(self._json(now)))
            if d is not None:
                with self._lock:
                    self._latest = Telemetry(d=d, t_rx=clock.now(), fake=True, n=self.seq)
                self.stats.accepted += 1

    def _json(self, now):
        return {"mode": self.mode, "speed": self.speed, "drive": self.drive, "wheel": int(self.wheel),
                "servo": int(round(self.servo)), "servoTarget": int(round(self.servo_target)),
                "rear": False, "left": False, "right": False, "hazard": False, "piOnline": True,
                "demoEnabled": self.mode == "AUTO", "demoStopLatched": self.phase_stop_latched,
                "manualIntent": self.drive, "adasPhase": self.phase, "adasSignal": 0, "usbProto": 1,
                "seq": self.seq, "ms": int((now - (self._t0 or now)) * 1000) & 0x7FFFFFFF, "boot": self.boot,
                "piAgeMs": 50, "assistAgeMs": 50, "assistCount": 0,
                "pwmPct": self.speed if self.drive else 0, "pwmDuty": int(self.speed * 2.55) if self.drive else 0,
                "ledL": False, "ledR": False, "stopReason": self.stop_reason, "fw": "MOCK-ESP-rev54"}


class MockEspServer:
    """WebSocket server around a MockEspCar, run in a thread (ws://127.0.0.1:<port>/)."""

    def __init__(self, car: MockEspCar | None = None, host="127.0.0.1", port=0):
        self.car = car or MockEspCar()
        self.host, self.port = host, port
        self.url = ""
        self.drop_next = False            # test hook: close all clients (connection loss)
        self._thread = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._clients: set = set()

    def start(self):
        self._thread = threading.Thread(target=lambda: asyncio.run(self._main()), name="mock-esp", daemon=True)
        self._thread.start()
        self._ready.wait(5)
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    async def _main(self):
        import websockets
        async with websockets.serve(self._handler, self.host, self.port) as srv:
            self.port = srv.sockets[0].getsockname()[1]
            self.url = f"ws://{self.host}:{self.port}/"
            self._ready.set()
            while not self._stop.is_set():
                self.car.step(clock.now())
                if self.drop_next:
                    self.drop_next = False
                    for c in list(self._clients):
                        await c.close()
                await asyncio.sleep(0.005)

    async def _handler(self, ws):
        self._clients.add(ws)
        self.car.on_connect(clock.now())
        try:
            async for raw in ws:
                self.car.on_command(raw if isinstance(raw, str) else raw.decode(), clock.now())
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._clients.discard(ws)
            self.car.on_disconnect(clock.now())


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Mock ESP32 WebSocket (no hardware)")
    ap.add_argument("--port", type=int, default=8181)
    a = ap.parse_args()
    srv = MockEspServer(port=a.port).start()
    print("mock ESP32 on", srv.url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.stop()


if __name__ == "__main__":
    main()
