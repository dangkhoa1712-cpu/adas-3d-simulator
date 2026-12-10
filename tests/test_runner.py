import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adas3d import clock  # noqa: E402
from adas3d.config import load_config  # noqa: E402
from adas3d.protocol import Telemetry  # noqa: E402
from adas3d.runner import Runner  # noqa: E402
from adas3d.scenario import build_library  # noqa: E402
from adas3d.vehicle import VehicleModel  # noqa: E402
from adas3d.world import World  # noqa: E402

CFG = load_config()


class StubWs:
    connected = True

    def __init__(self):
        self.sent = []
        self.on_event = lambda e: None

    def send(self, c):
        self.sent.append(c)
        return clock.now()

    def pause_keep(self):
        pass

    def disconnect(self):
        pass


def tele(n, drive=0, boot=5, t_rx=None, **kw):
    d = {"mode": "MANUAL", "speed": 100, "drive": drive, "servo": 90, "servoTarget": 90, "adasPhase": "WAIT",
         "demoEnabled": True, "demoStopLatched": False, "boot": boot, "seq": n, "usbProto": 1}
    d.update(kw)
    return Telemetry(d=d, t_rx=clock.now() if t_rx is None else t_rx, fake=False, n=n)


def setup(fake=False):
    tmp = tempfile.mkdtemp()
    scn = build_library()["M1"]
    world = World(scn.scene)
    veh = VehicleModel(CFG)
    veh.reset(0)
    ws = None if fake else StubWs()
    r = Runner(CFG, None, ws, None, Path(tmp), fake=fake)
    return r, scn, world, veh, ws


def tick(r, world, veh, t, now=None):
    now = clock.now() if now is None else now
    tr = world.truth(0, veh.s.x, veh.s.y, veh.s.psi, 0, 4.5, 1.8)
    r.tick(now, t, tr, 0.0, 0.0, False)


class RunnerTest(unittest.TestCase):
    def test_precondition_blocks_moving_car_and_missing_fw(self):
        r, scn, w, v, ws = setup()
        p = r.preconditions(scn, tele(1, drive=1), True)
        self.assertTrue(any("drive" in x for x in p))
        p = r.preconditions(scn, None, True)
        self.assertTrue(p)
        t = tele(1)
        del t.d["usbProto"]
        self.assertTrue(any("bản vá" in x for x in r.preconditions(scn, t, True)))
        self.assertTrue(any("Reset" in x for x in r.preconditions(scn, tele(1), False)))

    def test_telemetry_loss_is_invalid_and_sends_stop(self):
        r, scn, w, v, ws = setup()
        r.start(scn, w, v)
        tick(r, w, v, tele(1))
        old = tele(2, t_rx=clock.now() - 5.0)
        tick(r, w, v, old)
        self.assertEqual(r.result["verdict"], "INVALID")
        self.assertIn("STOP", ws.sent)

    def test_boot_change_invalid(self):
        r, scn, w, v, ws = setup()
        r.start(scn, w, v)
        tick(r, w, v, tele(1, boot=5))
        tick(r, w, v, tele(2, boot=6))
        self.assertEqual(r.result["verdict"], "INVALID")
        self.assertIn("reset", r.result["reason"])

    def test_fake_is_sim_only_and_sends_no_ws(self):
        r, scn, w, v, ws = setup(fake=True)
        r.start(scn, w, v)
        tick(r, w, v, tele(1))
        r.finish_by_user()
        self.assertEqual(r.result["verdict"], "SIM_ONLY")

    def test_real_steps_never_send_drive_commands(self):
        """New rule (NHIEM_VU): Start/scenario steps in REAL never emit ga/lái; only the driver does."""
        r, scn, w, v, ws = setup()
        r.start(scn, w, v)
        for i in range(1, 6):
            tick(r, w, v, tele(i))
        r.t0 -= 2.5                       # jump the run clock past the first steps
        tick(r, w, v, tele(7))
        tick(r, w, v, tele(8))
        self.assertEqual(ws.sent, [])                                    # nothing at all went to the Pi
        self.assertTrue(any(e["ev"] == "cmd_blocked" for e in r._events))  # but the attempt is logged
        self.assertFalse(any(e["ev"] == "cmd" for e in r._events))

    def test_fake_scripted_commands_are_off_by_default_and_fake_only(self):
        r, scn, w, v, ws = setup(fake=True)
        self.assertFalse(r.scripted_cmds)
        r.fake_esp = type("F", (), {"calls": [], "set_drive": lambda s, *a: s.calls.append(a), "do_stop": lambda s: None,
                                    "speed": 0, "servo_c": 90, "servo_l": 50, "set_servo": lambda s, x: None})()
        r.start(scn, w, v)
        r.t0 -= 2.5
        tick(r, w, v, tele(1))
        tick(r, w, v, tele(2))
        self.assertEqual(r.fake_esp.calls, [])                           # default OFF: nothing applied to the fake car
        r2, scn2, w2, v2, _ = setup(fake=True)
        r2.scripted_cmds = True
        r2.fake_esp = type("F", (), {"calls": [], "set_drive": lambda s, *a: s.calls.append(a), "do_stop": lambda s: None,
                                     "speed": 0, "servo_c": 90, "servo_l": 50, "set_servo": lambda s, x: None})()
        r2.start(scn2, w2, v2)
        r2.t0 -= 2.5
        tick(r2, w2, v2, tele(1))
        tick(r2, w2, v2, tele(2))
        self.assertTrue(r2.fake_esp.calls)                               # explicit opt-in works, still FAKE only

    def test_real_ignores_scripted_flag(self):
        r, scn, w, v, ws = setup()
        r.scripted_cmds = True                                           # even if someone sets it in REAL
        r.start(scn, w, v)
        r.t0 -= 2.5
        tick(r, w, v, tele(1))
        tick(r, w, v, tele(2))
        self.assertEqual(ws.sent, [])

    def test_collision_ends_run(self):
        r, scn, w, v, ws = setup()
        scn2 = build_library()["A4"]
        w2 = World(scn2.scene)
        v.reset(0)
        r.start(scn2, w2, v)
        v.s.y = w2.obstacles[0].y        # put ego on top of an obstacle
        v.s.x = w2.obstacles[0].x
        tick(r, w2, v, tele(1))
        self.assertEqual(r.result["end_reason"], f"va chạm với {w2.obstacles[0].id}")


if __name__ == "__main__":
    unittest.main()
