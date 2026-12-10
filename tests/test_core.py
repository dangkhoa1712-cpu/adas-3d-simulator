import asyncio
import json
import math
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adas3d import clock  # noqa: E402
from adas3d.config import load_config  # noqa: E402
from adas3d.protocol import Telemetry, parse_usb_line  # noqa: E402
from adas3d.scoring import Record, evaluate  # noqa: E402
from adas3d.usb_reader import UsbReader  # noqa: E402
from adas3d.vehicle import VehicleModel, pwm_to_speed, servo_to_norm  # noqa: E402
from adas3d.world import Obstacle, RoadSpec, SceneConfig, World  # noqa: E402
from adas3d.ws_commander import WsCommander, validate_command  # noqa: E402
from adas3d.scenario import build_library  # noqa: E402

CFG = load_config()
INST = json.loads(json.dumps({k: x for k, x in CFG.items() if not k.startswith("_")}))
INST["dynamics"]["enabled"] = False       # legacy instantaneous model: keeps the pure-mapping tests exact


def T(**kw):
    d = {"mode": "MANUAL", "speed": 100, "drive": 1, "wheel": 0, "servo": 90, "servoTarget": 90,
         "adasPhase": "CLEAR", "adasSignal": 0, "demoEnabled": True, "demoStopLatched": False}
    d.update(kw)
    return Telemetry(d=d, t_rx=0.0)


def TV(**kw):
    """Vehicle-test telemetry: the car uses the APPLIED PWM, so carry it explicitly (`speed` is ignored)."""
    t = T(**kw)
    t.d.setdefault("pwmPct", t.d["speed"] if t.d["drive"] else 0)
    return t


class Parser(unittest.TestCase):
    def test_ok(self):
        self.assertIsNotNone(parse_usb_line(b'{"mode":"AUTO","speed":93,"drive":1,"servo":90}\r\n'))

    def test_rejects_debug_and_garbage(self):
        for bad in (b"FWD PWM=255", b"PI >> ASSIST,CLEAR,0", b"{broken", b"", b"\xff\xfe{",
                    b'{"mode":"X","speed":1,"drive":1,"servo":90}',
                    b'{"mode":"AUTO","speed":true,"drive":1,"servo":90}',
                    b'{"mode":"AUTO","speed":1,"drive":5,"servo":90}',
                    b'{"mode":"AUTO","speed":1,"drive":1,"servo":90,"adasPhase":"JUMP"}',
                    b"[1,2]", b"{" + b"a" * 5000 + b"}"):
            self.assertIsNone(parse_usb_line(bad), bad)


V4_LINE = (b'{"mode":"MANUAL","speed":93,"drive":1,"wheel":0,"servo":90,"servoTarget":90,"servoLeft":50,'
           b'"servoCenter":90,"servoRight":130,"rear":false,"left":false,"right":false,"hazard":false,"piOnline":true,'
           b'"demoProtocol":2,"demoFirmware":4,"demoResumeRequired":false,"demoEnabled":true,"demoStopLatched":false,'
           b'"manualIntent":1,"adasPhase":"SLOW93","adasSignal":0,"seq":12,"ms":5000,"bootId":777,"adasEnabled":true,'
           b'"piAgeMs":30,"assistAgeMs":40,"pwmApplied":237,"leftOutput":true,"rightOutput":false,"brake":true,'
           b'"stopReason":"NONE"}\n')


class V4Test(unittest.TestCase):
    def test_v4_normalised(self):
        d = parse_usb_line(V4_LINE)
        self.assertEqual((d["boot"], d["pwmPct"], d["ledL"], d["ledR"], d["fw"]), (777, 93, True, False, "V4"))
        self.assertTrue(Telemetry(d=d, t_rx=0).has_ext)
        d0 = parse_usb_line(V4_LINE.replace(b'"pwmApplied":237', b'"pwmApplied":0'))
        self.assertEqual(d0["pwmPct"], 0)

    def test_last_assist_from_age(self):
        fr = []
        for i in range(30):
            age = (i % 2) * 40 + 10 if i < 12 else 100 + (i - 12) * 100     # ASSIST stops after frame 11
            stopped = i >= 14
            fr.append({"assistAgeMs": age, "drive": 0 if stopped else 1, "pwmPct": 0 if stopped else 80})
        c = [{"id": "x", "type": "stop_after", "trigger": {"type": "last_assist"}, "max_ms": "auto"}]
        r = evaluate("x", c, rec_from(frames(fr)))["checks"][0]
        self.assertEqual(r["status"], "PASS", r)


class FakeSerial:
    def __init__(self, data: bytes):
        self.data, self.eof, self.written = data, False, b""

    def read(self, n):
        if not self.data:
            self.eof = True
            return b""
        c, self.data = self.data[:n], self.data[n:]
        return c

    def write(self, b):  # must never be called
        self.written += b

    def close(self):
        pass


class UsbReaderTest(unittest.TestCase):
    def test_interleaved_debug_and_gaps(self):
        def j(seq, boot=7):
            return json.dumps({"mode": "MANUAL", "speed": 100, "drive": 0, "servo": 90, "seq": seq, "boot": boot}).encode()
        data = b"ADAS CAR READY\n" + j(1) + b"\nFWD PWM=255\n" + j(2) + b"\n{garbage\n" + j(5) + b"\n" + j(6, boot=9) + b"\n"
        ser = FakeSerial(data)
        r = UsbReader("X", 115200, opener=lambda: ser)
        r.start()
        time.sleep(0.4)
        r.stop()
        self.assertEqual(r.stats.accepted, 4)
        self.assertEqual(r.stats.rejected, 3)
        self.assertEqual(r.stats.seq_gaps, 2)          # 3 and 4 missing
        self.assertEqual(r.stats.boot_changes, 1)
        self.assertEqual(ser.written, b"")             # receive only


class VehicleTest(unittest.TestCase):
    def test_default_config_matches_reversed_firmware_steering(self):
        # Bundled firmware uses STEERING_REVERSED=true:
        # right command (+90) applies servo 50; left (-90) applies servo 130.
        for wheel, servo, direction in ((90, 50, 1), (-90, 130, -1)):
            with self.subTest(wheel=wheel):
                v = VehicleModel(INST)
                v.reset(0)
                s = v.step(TV(wheel=wheel, servo=servo), 0.5)
                self.assertGreater(s.x * direction, 0)
                self.assertLess(s.psi * direction, 0)

    def test_pwm_table(self):
        pts = [(0, 0.0), (80, 5.5), (93, 7.0), (100, 8.0)]
        self.assertEqual(pwm_to_speed(0, pts), 0.0)
        self.assertEqual(pwm_to_speed(93, pts), 7.0)
        self.assertAlmostEqual(pwm_to_speed(86.5, pts), 6.25)

    def test_servo_norm(self):
        self.assertEqual(servo_to_norm(90, 50, 90, 130), 0)
        self.assertEqual(servo_to_norm(130, 50, 90, 130), 1)
        self.assertEqual(servo_to_norm(50, 50, 90, 130), -1)
        self.assertEqual(servo_to_norm(200, 50, 90, 130), 1)

    def test_drive_zero_forces_zero_even_if_speed_kept(self):
        v = VehicleModel(INST)
        v.reset(0)
        s = v.step(TV(drive=0, speed=100), 1.0)
        self.assertEqual((s.v, s.y), (0.0, 0.0))

    def test_straight_and_turn_direction(self):
        c = json.loads(json.dumps({k: x for k, x in CFG.items() if not k.startswith("_")}))
        c["servo"]["servo_high_turns"] = "left"
        c["dynamics"]["enabled"] = False
        v = VehicleModel(c)
        v.reset(0)
        v.step(TV(speed=100, servo=90), 1.0)
        self.assertAlmostEqual(v.s.y, 8.0, places=2)
        self.assertAlmostEqual(v.s.x, 0.0, places=6)
        # servo_high_turns == left (config): servo 130 -> car moves to -x (left)
        v.reset(0)
        v.step(TV(speed=100, servo=130), 1.0)
        self.assertLess(v.s.x, -0.5)
        self.assertGreater(v.s.psi, 0)

    def test_no_self_centering(self):
        v = VehicleModel(INST)
        v.reset(0)
        for _ in range(100):
            v.step(TV(speed=93, servo=100), 0.05)
        self.assertGreater(abs(v.s.x), 5)             # drifts: nothing pulls it back

    def test_reverse_servo_direction_config(self):
        cfg = json.loads(json.dumps({k: v for k, v in CFG.items() if not k.startswith("_")}))
        cfg["servo"]["servo_high_turns"] = "right"      # V4 convention
        cfg["dynamics"]["enabled"] = False
        v = VehicleModel(cfg)
        v.reset(0)
        v.step(TV(speed=100, servo=130), 1.0)
        self.assertGreater(v.s.x, 0.5)


class WorldTest(unittest.TestCase):
    def test_collision_and_gap(self):
        sc = SceneConfig(obstacles=[Obstacle("a", "car", 1, 20.0)])
        w = World(sc)
        f = w.truth(0, 0, 0, 0, 0, 4.5, 1.8)
        self.assertIsNone(f.collision)
        self.assertAlmostEqual(f.front_gap, 20 - 4.5 / 2 - (4.5 - 0.9), places=2)
        f = w.truth(0, 0, 17.0, 0, 0, 4.5, 1.8)
        self.assertEqual(f.collision, "a")

    def test_adjacent_lane_no_collision_and_road_edge(self):
        sc = SceneConfig(obstacles=[Obstacle("a", "car", 0, 5.0)])
        w = World(sc)
        self.assertIsNone(w.truth(0, 0, 3.0, 0, 0, 4.5, 1.8).collision)
        self.assertTrue(w.truth(0, 4.9, 0, 0, 0, 4.5, 1.8).out_of_road)
        self.assertFalse(w.truth(0, 3.5, 0, 0, 0, 4.5, 1.8).out_of_road)


def rec_from(frames, events=(), truth=(), duration=None, fake=False, verified=True):
    cfg = json.loads(json.dumps({k: v for k, v in CFG.items() if not k.startswith("_")}))
    cfg["servo"]["steer_direction_verified"] = verified
    cfg["servo"]["servo_high_turns"] = "left"    # tests below assume servo>90 = vehicle left
    tele = [(t, d) for t, d in frames]
    return Record(tele=tele, truth=list(truth), events=list(events), fake=fake,
                  duration=duration if duration is not None else (tele[-1][0] if tele else 0), cfg=cfg)


def frames(spec, dt=0.1, **base):
    out = []
    for i, ch in enumerate(spec):
        d = T(**base).d.copy()
        d.update(ch)
        out.append((i * dt, d))
    return out


class ScoringTest(unittest.TestCase):
    def test_fake_never_passes(self):
        r = evaluate("x", [{"id": "t", "type": "telemetry"}], rec_from(frames([{}] * 10), fake=True))
        self.assertEqual(r["verdict"], "SIM_ONLY")

    def test_invalid_overrides(self):
        rec = rec_from(frames([{}] * 10))
        rec.invalid_reason = "USB lost"
        self.assertEqual(evaluate("x", [], rec)["verdict"], "INVALID")

    def test_missing_fields_inconclusive_not_pass(self):
        r = evaluate("x", [{"id": "b", "type": "blink_per_decrease"}], rec_from(frames([{}] * 10)))
        self.assertEqual(r["checks"][0]["status"], "INCONCLUSIVE")

    def test_stop_after_phase_pass_and_fail(self):
        base = dict(ledL=False, ledR=False, pwmPct=80)
        ok = frames([{"adasPhase": "SLOW80"}] * 5 + [{"adasPhase": "STOP", "drive": 0, "pwmPct": 0, "demoStopLatched": True}] * 20, **base)
        c = [{"id": "s", "type": "stop_after", "trigger": {"type": "phase", "phases": ["STOP"]}, "max_ms": 300,
              "require_latched": True}]
        self.assertEqual(evaluate("x", c, rec_from(ok))["checks"][0]["status"], "PASS")
        late = frames([{"adasPhase": "SLOW80"}] * 5 + [{"adasPhase": "STOP", "drive": 1}] * 6 +
                      [{"adasPhase": "STOP", "drive": 0, "pwmPct": 0, "demoStopLatched": True}] * 10, **base)
        self.assertEqual(evaluate("x", c, rec_from(late))["checks"][0]["status"], "FAIL")

    def test_stay_stopped_detects_resume(self):
        f = frames([{"drive": 0, "pwmPct": 0}] * 10 + [{"drive": 1}] * 5 + [{"drive": 0}] * 5)
        ev = [{"ev": "cmd", "cmd": "STOP", "t": 0.0}]
        c = [{"id": "s", "type": "stay_stopped", "after": {"type": "cmd", "prefix": "STOP"}, "hold_s": 1.5}]
        self.assertEqual(evaluate("x", c, rec_from(f, ev))["checks"][0]["status"], "FAIL")

    def test_pwm_order(self):
        f = frames([{"speed": 100}] * 3 + [{"speed": 93}] * 3 + [{"speed": 80}] * 3)
        c = [{"id": "o", "type": "pwm_order", "expected": [100, 93, 80]}]
        self.assertEqual(evaluate("x", c, rec_from(f))["checks"][0]["status"], "PASS")
        c2 = [{"id": "o", "type": "pwm_order", "expected": [80, 93]}]
        self.assertEqual(evaluate("x", c2, rec_from(f))["checks"][0]["status"], "FAIL")

    def test_pwm_cap(self):
        f = frames([{"speed": 100, "adasPhase": "SLOW93"}])
        c = [{"id": "p", "type": "pwm_cap", "chosen": 100}]
        self.assertEqual(evaluate("x", c, rec_from(f))["checks"][0]["status"], "FAIL")

    def test_blink_count(self):
        # one decrease 100->93: expect 2 rising edges of ledL
        seq = [{"speed": 100, "pwmPct": 100, "ledL": False, "ledR": False}] * 3
        seq += [{"speed": 93, "pwmPct": 93, "ledL": x, "ledR": x} for x in (True, True, False, False, True, True, False, False)]
        seq += [{"speed": 93, "pwmPct": 93, "ledL": False, "ledR": False}] * 5
        c = [{"id": "b", "type": "blink_per_decrease"}]
        self.assertEqual(evaluate("x", c, rec_from(frames(seq)))["checks"][0]["status"], "PASS")
        seq2 = seq + [{"speed": 93, "pwmPct": 93, "ledL": True, "ledR": True}, {"speed": 93, "pwmPct": 93, "ledL": False, "ledR": False}]
        self.assertEqual(evaluate("x", c, rec_from(frames(seq2)))["checks"][0]["status"], "FAIL")

    def test_avoid_side_lock_and_unverified(self):
        # servo_high_turns=left => vehicle-left = servo toward 130. ASSIST gives only ~99 deg.
        f = frames([{"adasPhase": "LEFT", "adasSignal": -1, "servo": 99}] * 8)
        c = [{"id": "a", "type": "avoid_side", "side": "left", "min_lock": 0.9}]
        r = evaluate("x", c, rec_from(f))["checks"][0]
        self.assertEqual(r["status"], "FAIL")
        f2 = frames([{"adasPhase": "LEFT", "adasSignal": -1, "servo": 128}] * 8)
        self.assertEqual(evaluate("x", c, rec_from(f2))["checks"][0]["status"], "PASS")
        self.assertEqual(evaluate("x", c, rec_from(f2, verified=False))["checks"][0]["status"], "INCONCLUSIVE")
        f3 = frames([{"adasPhase": "RIGHT", "adasSignal": 1, "servo": 60}] * 8)
        self.assertEqual(evaluate("x", c, rec_from(f3))["checks"][0]["status"], "FAIL")

    def test_final_lane(self):
        tf = [{"t": i * 0.1, "ego_x": -3.5, "ego_y": i, "ego_psi": 0.0, "ego_v": 5, "lane": 0,
               "lane_offset": {0: 0.1, 1: -3.4, 2: -6.9}, "front_gap": None, "front_id": None,
               "collision": None, "out_of_road": False} for i in range(100)]
        f = frames([{"adasPhase": "LEFT", "adasSignal": -1}] * 100)
        c = [{"id": "l", "type": "final_lane", "policy": "keep_new", "hold_s": 2.0}]
        self.assertEqual(evaluate("x", c, rec_from(f, truth=tf, duration=9.9))["checks"][0]["status"], "PASS")
        c2 = [{"id": "l", "type": "final_lane", "policy": "return_original", "hold_s": 2.0}]
        self.assertEqual(evaluate("x", c2, rec_from(f, truth=tf, duration=9.9))["checks"][0]["status"], "FAIL")

    def test_last_assist_trigger(self):
        # assistCount stops growing at frame 9 -> trigger; stop must follow within 400+200 ms
        fr = []
        for i in range(30):
            cnt = min(i, 9)
            stopped = i >= 13
            fr.append({"assistCount": cnt, "drive": 0 if stopped else 1, "pwmPct": 0 if stopped else 80})
        c = [{"id": "x", "type": "stop_after", "trigger": {"type": "last_assist"}, "max_ms": "auto"}]
        r = evaluate("x", c, rec_from(frames(fr)))["checks"][0]
        self.assertEqual(r["status"], "PASS", r)


class WsTest(unittest.TestCase):
    def test_validate(self):
        for ok in ("STOP", "DRIVE,F", "SPEED,80", "DEMO,ON", "MODE,AUTO"):
            validate_command(ok)
        for bad in ("ASSIST,LEFT,-20", "CTRL,F,80,0", "CAL,1,2,3", "KEEP", "LIGHT,REAR,1", "STOP\nDRIVE,F"):
            with self.assertRaises(ValueError):
                validate_command(bad)

    def test_keep_only_while_held(self):
        import websockets
        got = []

        async def handler(ws):
            async for m in ws:
                got.append((time.monotonic(), m))

        async def serve(ready, stop_evt):
            async with websockets.serve(handler, "127.0.0.1", 18081):
                ready.set()
                while not stop_evt.is_set():
                    await asyncio.sleep(0.02)

        ready, stop_evt = threading.Event(), threading.Event()
        th = threading.Thread(target=lambda: asyncio.run(serve(ready, stop_evt)), daemon=True)
        th.start()
        ready.wait(3)
        ws = WsCommander("ws://127.0.0.1:18081", keep_interval_ms=100)
        ws.connect()
        for _ in range(100):
            if ws.connected:
                break
            time.sleep(0.05)
        self.assertTrue(ws.connected)
        time.sleep(0.5)
        self.assertEqual([m for _, m in got if m == "KEEP"], [])     # not held -> no KEEP
        ws.send("DRIVE,F")
        time.sleep(0.8)
        n_hold = len([m for _, m in got if m == "KEEP"])
        self.assertGreaterEqual(n_hold, 5)
        ws.send("DRIVE,S")
        time.sleep(0.3)
        n_after = len([m for _, m in got if m == "KEEP"])
        time.sleep(0.5)
        self.assertEqual(n_after, len([m for _, m in got if m == "KEEP"]))
        self.assertIn("DRIVE,F", [m for _, m in got])
        ws.send("DRIVE,F")
        time.sleep(0.3)
        ws.pause_keep()
        time.sleep(0.2)
        n1 = len([m for _, m in got if m == "KEEP"])
        time.sleep(0.5)
        self.assertEqual(n1, len([m for _, m in got if m == "KEEP"]))
        ws.shutdown()
        stop_evt.set()


class ScenarioLib(unittest.TestCase):
    def test_all_cases_defined(self):
        lib = build_library()
        want = {"M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "A1", "A2", "A3", "A4", "A5", "A6",
                "A7", "A8", "A9", "R1", "R2", "T_LR"}
        self.assertTrue(want <= set(lib))
        for s in lib.values():
            for c in s.checks:
                from adas3d.scoring import CHECKS
                self.assertIn(c["type"], CHECKS, (s.id, c))
            for st in s.steps:
                for cmd in st.get("cmds", []):
                    validate_command(cmd)


if __name__ == "__main__":
    unittest.main()
