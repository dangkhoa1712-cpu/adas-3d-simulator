"""Tests for the same-direction test plan: ESP-driven vehicle dynamics, curved road, cut-in traffic,
per-run metrics, new scoring checks, vision loss and stale-data warnings."""
import json
import math
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adas3d import clock  # noqa: E402
from adas3d.config import load_config  # noqa: E402
from adas3d.metrics import compute_metrics, format_table  # noqa: E402
from adas3d.protocol import Telemetry, parse_usb_line  # noqa: E402
from adas3d.runner import Runner  # noqa: E402
from adas3d.scenario import build_library  # noqa: E402
from adas3d.scoring import CHECKS, Record, evaluate  # noqa: E402
from adas3d import vehicle  # noqa: E402
from adas3d.vehicle import VehicleModel  # noqa: E402
from adas3d.world import Obstacle, RoadSpec, SceneConfig, World, obb_corners, poly_distance  # noqa: E402

CFG = load_config()
ROOT = Path(__file__).resolve().parent.parent


def T(**kw):
    d = {"mode": "MANUAL", "speed": 100, "drive": 1, "wheel": 0, "servo": 90, "servoTarget": 90,
         "adasPhase": "CLEAR", "adasSignal": 0, "demoEnabled": True, "demoStopLatched": False, "pwmPct": 100}
    d.update(kw)
    return Telemetry(d=d, t_rx=0.0)


def run_steps(v, tele, seconds, dt=0.02):
    for _ in range(int(round(seconds / dt))):
        v.step(tele, dt)


class DynamicsTest(unittest.TestCase):
    def test_default_parameters_are_near_zero_inertia(self):
        self.assertLessEqual(vehicle.BRAKE_TIME, 0.15)
        self.assertTrue(0.2 <= vehicle.ACCEL_TIME <= 0.3)
        self.assertLessEqual(vehicle.SLOW_TIME, 0.2)

    def test_speed_up_reaches_target_in_accel_time(self):
        v = VehicleModel(CFG)
        v.reset(0)
        v.step(T(), vehicle.ACCEL_TIME / 2)
        self.assertAlmostEqual(v.s.v, vehicle.MAX_SPEED_MS / 2, places=3)
        v.step(T(), vehicle.ACCEL_TIME / 2 + 0.01)
        self.assertEqual(v.s.v, vehicle.MAX_SPEED_MS)

    def test_stop_is_prompt_and_does_not_drift(self):
        v = VehicleModel(CFG)
        v.reset(0)
        run_steps(v, T(), 2.0)
        self.assertEqual(v.s.v, vehicle.MAX_SPEED_MS)
        y0, t = v.s.y, 0.0
        stop = T(drive=0, pwmPct=0)
        v.step(stop, 0.016)                                         # first tick after the stop packet
        self.assertLess(v.s.v, vehicle.MAX_SPEED_MS - 1.0)          # braking has already started
        t += 0.016
        while v.s.v > 0.0 and t < 1.0:
            v.step(stop, 0.016)
            t += 0.016
        self.assertEqual(v.s.v, 0.0)
        self.assertLessEqual(t, 0.2)                                # at rest within 0.2 s
        self.assertLess(v.s.y - y0, 4.5)                            # drift under one body length
        self.assertLess(v.s.y - y0, 1.0)                            # (and in practice well under)
        y1 = v.s.y
        run_steps(v, stop, 1.0)
        self.assertEqual(v.s.y, y1)                                 # no further creep

    def test_pwm_zero_with_drive_on_also_stops(self):
        v = VehicleModel(CFG)
        v.reset(0)
        run_steps(v, T(), 2.0)
        run_steps(v, T(drive=1, pwmPct=0), 0.2)
        self.assertEqual(v.s.v, 0.0)

    def test_snap_below_threshold(self):
        v = VehicleModel(CFG)
        v.reset(0)
        v.s.v = vehicle.STOP_SNAP_SPEED * 0.9
        v.step(T(drive=0, pwmPct=0), 0.001)
        self.assertEqual(v.s.v, 0.0)

    def test_step_down_levels_follow_within_slow_time(self):
        v = VehicleModel(CFG)
        v.reset(0)
        run_steps(v, T(pwmPct=100), 2.0)
        for pwm, ratio in ((93, 7.0 / 8.0), (80, 5.5 / 8.0)):
            run_steps(v, T(pwmPct=pwm), vehicle.SLOW_TIME)
            self.assertAlmostEqual(v.s.v, vehicle.MAX_SPEED_MS * ratio, places=3)
            self.assertGreater(v.s.v, 0.0)                          # a step down is not a stop

    def test_speed_field_is_ignored(self):
        v = VehicleModel(CFG)
        v.reset(0)
        t = Telemetry(d={"mode": "MANUAL", "speed": 100, "drive": 1, "servo": 90}, t_rx=0.0)   # no applied PWM
        run_steps(v, t, 2.0)
        self.assertEqual(v.s.v, 0.0)
        t2 = T(speed=100, pwmPct=0)
        run_steps(v, t2, 2.0)
        self.assertEqual(v.s.v, 0.0)

    def test_uses_applied_pwm_never_requested(self):
        line = json.dumps({"mode": "MANUAL", "speed": 100, "requestedPWM": 100, "drive": 1, "servo": 90,
                           "pwmApplied": 128, "demoFirmware": 4})
        t = Telemetry(d=parse_usb_line(line), t_rx=0.0)
        self.assertEqual(t.pwm_applied, 50)
        v = VehicleModel(CFG)
        v.reset(0)
        run_steps(v, t, 2.0)
        self.assertAlmostEqual(v.s.v, vehicle.MAX_SPEED_MS * (50 / 80 * 5.5) / 8.0, places=3)

    def test_max_speed_is_a_tunable_constant(self):
        with mock.patch.object(vehicle, "MAX_SPEED_MS", 2.0):
            v = VehicleModel(CFG)
            v.reset(0)
            run_steps(v, T(), 2.0)
            self.assertAlmostEqual(v.s.v, 2.0, places=6)
            run_steps(v, T(pwmPct=93), 1.0)
            self.assertAlmostEqual(v.s.v, 2.0 * 7.0 / 8.0, places=6)

    def test_pwm_is_not_kmh(self):
        v = VehicleModel(CFG)
        v.reset(0)
        run_steps(v, T(), 2.0)
        self.assertLess(v.s.v * 3.6, 100.0)

    def test_steering_changes_heading_gradually(self):
        v = VehicleModel(CFG)
        v.reset(0)
        run_steps(v, T(), 2.0)
        x0, psi0 = v.s.x, v.s.psi
        v.step(T(servo=130), 0.1)                                # servo jumps to its end stop
        self.assertAlmostEqual(abs(math.degrees(v.s.delta)), 9.0, places=1)   # 90 deg/s * 0.1 s
        self.assertLess(abs(v.s.x - x0), 0.1)                    # no sideways teleport
        self.assertLess(abs(v.s.psi - psi0), math.radians(3))
        run_steps(v, T(servo=130), 0.5)
        self.assertAlmostEqual(abs(math.degrees(v.s.delta)), CFG["vehicle"]["max_wheel_deg"], places=3)

    def test_freeze_does_not_extrapolate(self):
        v = VehicleModel(CFG)
        v.reset(0)
        run_steps(v, T(), 3.0)
        v.freeze()
        y = v.s.y
        self.assertEqual(v.s.v, 0.0)
        self.assertEqual(v.s.y, y)

    def test_block_holds_the_car_until_reset(self):
        v = VehicleModel(CFG)
        v.reset(0)
        run_steps(v, T(), 2.0)
        v.block((0.0, 12.0, 0.0))
        self.assertEqual((v.s.y, v.s.v), (12.0, 0.0))
        run_steps(v, T(), 2.0)                                   # ESP still says "go": the car does not move
        self.assertEqual((v.s.y, v.s.v), (12.0, 0.0))
        v.reset(0)
        run_steps(v, T(), 1.0)
        self.assertGreater(v.s.v, 0.0)

    def test_no_tunnelling_through_the_car_ahead(self):
        w = World(SceneConfig(obstacles=[Obstacle("lead", "car", 1, 30.0)]))
        v = VehicleModel(CFG)
        v.reset(0)
        first_hit = None
        for i in range(600):
            pose0 = (v.s.x, v.s.y, v.s.psi)
            v.step(T(), 0.016)
            tr = w.truth(i * 0.016, v.s.x, v.s.y, v.s.psi, v.s.v, 4.5, 1.8)
            if tr.collision and not v.blocked:
                first_hit = i * 0.016
                v.block(pose0)
            after = w.truth(0, v.s.x, v.s.y, v.s.psi, v.s.v, 4.5, 1.8)
            self.assertIsNone(after.collision if v.blocked else None)
        self.assertIsNotNone(first_hit)
        self.assertTrue(v.blocked)
        self.assertEqual(v.s.v, 0.0)
        self.assertLess(v.s.y, 30.0)                              # stayed behind the lead car


class CurveTest(unittest.TestCase):
    def setUp(self):
        self.road = RoadSpec(length=1000.0, curve=(100.0, 300.0, 10.0))

    def test_centre_line_is_smooth_and_bounded(self):
        r = self.road
        self.assertEqual(r.center_x(50), 0.0)
        self.assertEqual(r.center_x(400), 0.0)
        self.assertAlmostEqual(r.center_x(250), 10.0, places=6)
        self.assertAlmostEqual(r.slope(100.0001), 0.0, places=3)             # no kink at the start
        mx = max(abs(r.slope(y)) for y in range(100, 400))
        self.assertLess(math.degrees(math.atan(mx)), 8.0)                     # gentle: < 8 deg

    def test_straight_road_unchanged(self):
        r = RoadSpec()
        self.assertEqual(r.lane_center(0), -3.5)
        self.assertEqual(r.lane_center(1, 123.0), 0.0)
        self.assertEqual(r.lane_center(2, 500.0), 3.5)
        self.assertEqual(r.heading(77.0), 0.0)

    def test_car_tracking_lane_centre_has_zero_offset(self):
        w = World(SceneConfig(road=self.road))
        for y in (150.0, 200.0, 250.0, 330.0):
            for lane in (0, 1, 2):
                x = self.road.lane_center(lane, y)
                f = w.truth(0, x, y, self.road.heading(y), 8.0, 4.5, 1.8)
                self.assertAlmostEqual(f.lane_offset[lane], 0.0, places=9)
                self.assertAlmostEqual(f.heading_err, 0.0, places=9)
                self.assertEqual(f.lane, lane)
                self.assertFalse(f.out_of_road)

    def test_driving_straight_on_the_bend_drifts_and_is_measured(self):
        w = World(SceneConfig(road=self.road))
        y = 250.0                                # centre line is 10 m to the right here
        f = w.truth(0, 0.0, y, 0.0, 8.0, 4.5, 1.8)
        self.assertTrue(f.out_of_road or abs(f.lane_offset[1]) > 5.0)
        # a car heading straight on the bend has a heading error against the lane direction
        y = 180.0
        f = w.truth(0, self.road.lane_center(1, y), y, 0.0, 8.0, 4.5, 1.8)
        self.assertGreater(abs(f.heading_err), math.radians(2))

    def test_obstacle_follows_the_bend(self):
        sc = SceneConfig(road=self.road, obstacles=[Obstacle("a", "car", 2, 200.0, speed=5.0)])
        w = World(sc)
        for _ in range(100):
            w.step(0.1, 0.0)
        o = w.obstacles[0]
        self.assertAlmostEqual(self.road.lateral(o.x, o.y), 3.5, places=6)
        self.assertAlmostEqual(o.psi, self.road.heading(o.y), places=6)

    def test_road_mesh_builds_for_curve(self):
        from panda3d.core import NodePath
        from adas3d import models3d
        np_ = models3d.make_road(self.road, NodePath("t"), seed=1)
        self.assertGreater(np_.getNumChildren(), 3)
        flat = models3d.make_road(RoadSpec(length=1000.0), NodePath("t2"), seed=1)
        self.assertGreater(np_.getNumChildren(), 0)
        self.assertGreater(flat.getNumChildren(), 0)


class CutInTest(unittest.TestCase):
    def test_cut_in_starts_on_gap_and_finishes_in_lane(self):
        cut = {"when_ahead_m": 28.0, "to_lane": 1, "duration_s": 2.0}
        w = World(SceneConfig(obstacles=[Obstacle("c", "car", 2, 40.0, speed=2.0, cut=cut)]))
        ego_y, events, started = 0.0, [], None
        for i in range(400):
            ego_y += 8.0 * 0.05
            ev = w.step(0.05, ego_y)
            events += ev
            if any(e["name"] == "cut_in_start" for e in ev) and started is None:
                started = i
                self.assertLessEqual(w.obstacles[0].y - ego_y, 28.0 + 0.01)
                self.assertAlmostEqual(w.obstacles[0].lat, 3.5, delta=0.05)   # just starting to move
        names = [e["name"] for e in events]
        self.assertEqual(names, ["cut_in_start", "cut_in_done"])
        o = w.obstacles[0]
        self.assertEqual(o.lane, 1)
        self.assertAlmostEqual(o.lat, 0.0, places=6)
        self.assertAlmostEqual(o.psi, 0.0, places=6)

    def test_cutter_stays_parked_before_the_run(self):
        cut = {"when_ahead_m": 28.0, "to_lane": 1, "duration_s": 2.0}
        w = World(SceneConfig(obstacles=[Obstacle("c", "car", 2, 40.0, speed=2.0, cut=cut),
                                         Obstacle("t", "car", 0, 40.0, speed=2.0)]))
        for _ in range(200):
            w.step(0.05, None, None)                      # pre-start traffic step
        c, t = w.obstacles
        self.assertEqual(c.y, 40.0)                       # scripted cutter does not run away
        self.assertGreater(t.y, 40.0)                     # ordinary traffic does move

    def test_cut_in_falls_back_to_run_time(self):
        cut = {"when_ahead_m": 28.0, "at_s": 12.0, "to_lane": 1, "duration_s": 2.0}
        w = World(SceneConfig(obstacles=[Obstacle("c", "car", 2, 40.0, speed=2.0, cut=cut)]))
        ev = []
        for i in range(400):                               # ego stays at y=0: the gap never closes
            ev += w.step(0.05, 0.0, i * 0.05)
        self.assertEqual([e["name"] for e in ev], ["cut_in_start", "cut_in_done"])
        self.assertEqual(w.obstacles[0].lane, 1)

    def test_no_cut_without_trigger(self):
        w = World(SceneConfig(obstacles=[Obstacle("c", "car", 2, 400.0, speed=0.0,
                                                  cut={"when_ahead_m": 28.0, "to_lane": 1})]))
        for _ in range(50):
            self.assertEqual(w.step(0.05, 0.0), [])
        self.assertEqual(w.obstacles[0].lane, 2)


class GeometryTest(unittest.TestCase):
    def test_poly_distance(self):
        a = obb_corners(0, 0, 0, 4.0, 2.0, center=True)
        b = obb_corners(0, 10.0, 0, 4.0, 2.0, center=True)
        self.assertAlmostEqual(poly_distance(a, b), 6.0, places=6)
        c = obb_corners(1.0, 1.0, 0, 4.0, 2.0, center=True)
        self.assertEqual(poly_distance(a, c), 0.0)
        d = obb_corners(5.0, 0.0, 0, 4.0, 2.0, center=True)               # 5 - 1 - 1 = 3 m side gap
        self.assertAlmostEqual(poly_distance(a, d), 3.0, places=6)

    def test_truth_reports_min_distance(self):
        w = World(SceneConfig(obstacles=[Obstacle("a", "car", 1, 20.0)]))
        f = w.truth(0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.8)
        self.assertAlmostEqual(f.min_dist, 20 - 2.25 - 3.6, places=6)
        f = w.truth(0, 0.0, 17.0, 0.0, 0.0, 4.5, 1.8)
        self.assertEqual(f.min_dist, 0.0)


# ------------------------------------------------------------------- metrics / checks
def tf(t, lat=0.0, v=8.0, herr=0.0, gap=None, md=None, collision=None, out=False, y=None):
    offs = {0: lat + 3.5, 1: lat, 2: lat - 3.5}
    lane = min(offs, key=lambda i: abs(offs[i]))
    return {"t": t, "ego_x": lat, "ego_y": (t * v if y is None else y), "ego_psi": 0.0, "ego_v": v, "lane": lane,
            "lane_offset": offs, "front_gap": gap, "front_id": None, "collision": collision, "out_of_road": out,
            "heading_err": herr, "min_dist": md}


def tele_frames(spec, dt=0.1):
    out = []
    for i, ch in enumerate(spec):
        d = {"mode": "AUTO", "speed": 100, "drive": 1, "servo": 90, "servoTarget": 90, "adasPhase": "CLEAR",
             "adasSignal": 0, "demoEnabled": True, "demoStopLatched": False, "pwmPct": 100, "stopReason": "-"}
        d.update(ch)
        out.append((i * dt, d))
    return out


def make_rec(tele, truth, events=(), verified=True, fake=False):
    cfg = json.loads(json.dumps({k: v for k, v in CFG.items() if not k.startswith("_")}))
    cfg["servo"]["steer_direction_verified"] = verified
    cfg["servo"]["servo_high_turns"] = "left"
    return Record(tele=tele, truth=list(truth), events=list(events), fake=fake,
                  duration=truth[-1]["t"] if truth else 0.0, cfg=cfg)


def lane_change_record(return_to_old=False, slow=False):
    """Left avoidance from lane 1 to lane 0 (lateral 0 -> -3.5), then 25 s on the new lane."""
    truth, tele = [], []
    n = 400
    for i in range(n):
        t = i * 0.1
        t0, dur = 2.0, (12.0 if slow else 4.0)
        if t < t0:
            lat, herr = 0.0, 0.0
        elif t < t0 + dur:
            p = (t - t0) / dur
            lat = -3.5 * (p * p * (3 - 2 * p))
            herr = math.radians(6) * math.sin(math.pi * p)
        else:
            lat, herr = -3.5, 0.0
        if return_to_old and t > 25.0:
            lat = 0.0
        truth.append(tf(t, lat=lat, herr=herr, md=(5.0 if t < 8 else None)))
        phase = "LEFT" if 2.0 <= t < 3.0 else "CLEAR"
        servo = 130 if 2.0 <= t < 3.2 else 90
        tele.append((t, {"mode": "AUTO", "speed": 100, "drive": 1, "servo": servo, "servoTarget": servo,
                         "adasPhase": phase, "adasSignal": -1 if phase == "LEFT" else 0, "demoEnabled": True,
                         "demoStopLatched": False, "pwmPct": 80}))
    return make_rec(tele, truth)


class MetricsTest(unittest.TestCase):
    def test_lane_change_metrics(self):
        m = compute_metrics(lane_change_record())
        lc = m["lane_change"]
        self.assertEqual(lc["avoid_side"], "left")
        self.assertEqual(lc["new_lane"], 0)
        self.assertTrue(3.0 < lc["completion_s"] < 5.5, lc)
        self.assertFalse(lc["returned_to_original"])
        self.assertLess(lc["max_offset_after_m"], 0.05)
        self.assertGreater(lc["hold_s"], 25)
        self.assertAlmostEqual(lc["steer_longest_run_s"], 1.2, delta=0.15)
        self.assertEqual(m["min_body_distance_m"], 5.0)
        self.assertIsNone(m["collision"])
        self.assertTrue(any(tr["field"] == "adasPhase" and tr["to"] == "LEFT" for tr in m["esp_transitions"]))
        rows = dict(format_table(m))
        self.assertIn("Thời gian hoàn thành chuyển làn", rows)
        json.dumps(m)                                              # must be serialisable for result.json

    def test_checks_on_good_lane_change(self):
        rec = lane_change_record()
        r = evaluate("A2", [{"id": "lc", "type": "lane_change"},
                            {"id": "hold", "type": "lane_hold_after_avoid", "side": "left", "min_hold_s": 8.0},
                            {"id": "clr", "type": "min_clearance", "min_m": 0.3}], rec)
        self.assertEqual([c["status"] for c in r["checks"]], ["PASS", "PASS", "PASS"], r["checks"])
        self.assertIn("lane_change", r["metrics"])

    def test_hold_fails_when_car_returns_to_old_lane(self):
        r = evaluate("A2", [{"id": "hold", "type": "lane_hold_after_avoid", "side": "left", "min_hold_s": 8.0}],
                     lane_change_record(return_to_old=True))
        self.assertEqual(r["checks"][0]["status"], "FAIL")
        self.assertIn("về làn cũ: True", r["checks"][0]["detail"])

    def test_hold_wrong_side_fails(self):
        r = evaluate("A3", [{"id": "hold", "type": "lane_hold_after_avoid", "side": "right", "min_hold_s": 8.0}],
                     lane_change_record())
        self.assertEqual(r["checks"][0]["status"], "FAIL")

    def test_slow_lane_change_fails_time_limit(self):
        r = evaluate("A2", [{"id": "lc", "type": "lane_change", "max_s": 8.0}], lane_change_record(slow=True))
        self.assertEqual(r["checks"][0]["status"], "FAIL")

    def test_hold_inconclusive_when_runway_short_or_direction_unverified(self):
        rec = lane_change_record()
        rec.truth = [f for f in rec.truth if f["t"] < 9.0]
        rec.tele = [x for x in rec.tele if x[0] < 9.0]
        r = evaluate("A2", [{"id": "hold", "type": "lane_hold_after_avoid", "min_hold_s": 8.0}], rec)
        self.assertEqual(r["checks"][0]["status"], "INCONCLUSIVE")
        rec2 = lane_change_record()
        rec2.cfg["servo"]["steer_direction_verified"] = False
        r = evaluate("A2", [{"id": "hold", "type": "lane_hold_after_avoid"}], rec2)
        self.assertEqual(r["checks"][0]["status"], "INCONCLUSIVE")

    def test_lane_keeping_pass_and_fail(self):
        truth = [tf(i * 0.1, lat=0.3 * math.sin(i * 0.05)) for i in range(900)]
        tele = tele_frames([{}] * 900)
        r = evaluate("E1", [{"id": "k", "type": "lane_keeping", "min_m": 100}, {"id": "s", "type": "no_unexpected_stop"}],
                     make_rec(tele, truth))
        self.assertEqual([c["status"] for c in r["checks"]], ["PASS", "PASS"], r["checks"])
        drift = [tf(i * 0.1, lat=min(0.01 * i, 1.6)) for i in range(900)]
        r = evaluate("E1", [{"id": "k", "type": "lane_keeping", "min_m": 100}], make_rec(tele, drift))
        self.assertEqual(r["checks"][0]["status"], "FAIL")
        self.assertGreater(r["metrics"]["marking_cross_s"], 0)

    def test_lane_keeping_inconclusive_if_car_barely_moved(self):
        truth = [tf(i * 0.1, v=0.0) for i in range(100)]
        r = evaluate("E1", [{"id": "k", "type": "lane_keeping", "min_m": 100}], make_rec(tele_frames([{}] * 100), truth))
        self.assertEqual(r["checks"][0]["status"], "INCONCLUSIVE")

    def test_unexpected_stop_counted_but_commanded_and_obstacle_stops_are_not(self):
        spec = [{}] * 400 + [{"drive": 0, "pwmPct": 0, "stopReason": "X"}] * 20 + [{}] * 400
        truth = [tf(i * 0.1) for i in range(820)]
        r = evaluate("E1", [{"id": "s", "type": "no_unexpected_stop"}], make_rec(tele_frames(spec), truth))
        self.assertEqual(r["checks"][0]["status"], "FAIL")
        self.assertEqual(r["metrics"]["stops_unexpected"], 1)
        ev = [{"t": 39.5, "ev": "cmd", "cmd": "DRIVE,S"}]
        r = evaluate("E1", [{"id": "s", "type": "no_unexpected_stop"}], make_rec(tele_frames(spec), truth, ev))
        self.assertEqual(r["checks"][0]["status"], "PASS")
        truth2 = [tf(i * 0.1, gap=12.0 if 395 <= i <= 405 else None) for i in range(820)]
        r = evaluate("E1", [{"id": "s", "type": "no_unexpected_stop"}], make_rec(tele_frames(spec), truth2))
        self.assertEqual(r["checks"][0]["status"], "PASS")

    def test_collision_and_out_of_road_reported(self):
        truth = [tf(i * 0.1, collision="lead" if i == 50 else None, out=(i == 60), md=0.0 if i == 50 else 4.0)
                 for i in range(80)]
        r = evaluate("X", [{"id": "c", "type": "no_collision"}, {"id": "m", "type": "min_clearance"}],
                     make_rec(tele_frames([{}] * 80), truth))
        self.assertEqual(r["metrics"]["collision"]["id"], "lead")
        self.assertEqual(r["metrics"]["out_of_road_t"], 6.0)
        self.assertEqual(r["metrics"]["min_body_distance_m"], 0.0)
        self.assertEqual([c["status"] for c in r["checks"]], ["FAIL", "FAIL"])

    def test_vision_loss_stop_and_no_resume(self):
        spec = [{}] * 15 + [{"drive": 0, "pwmPct": 0}] * 40
        truth = [tf(i * 0.1) for i in range(55)]
        ev = [{"t": 1.0, "ev": "vision", "mode": "freeze"}]
        checks = [{"id": "stop", "type": "stop_after", "trigger": {"type": "vision"}, "max_ms": 1500},
                  {"id": "stay", "type": "stay_stopped", "after": {"type": "vision"}, "hold_s": None}]
        r = evaluate("V1", checks, make_rec(tele_frames(spec), truth, ev))
        self.assertEqual([c["status"] for c in r["checks"]], ["PASS", "PASS"], r["checks"])
        # never stops -> FAIL ; stops but resumes -> FAIL
        r = evaluate("V1", checks, make_rec(tele_frames([{}] * 55), truth, ev))
        self.assertEqual(r["checks"][0]["status"], "FAIL")
        spec2 = [{}] * 15 + [{"drive": 0, "pwmPct": 0}] * 10 + [{}] * 30
        r = evaluate("V1", checks, make_rec(tele_frames(spec2), truth, ev))
        self.assertEqual(r["checks"][1]["status"], "FAIL")

    def test_stops_clear_after_cut_in(self):
        truth = [tf(i * 0.1, v=max(0.0, 8.0 - 4.0 * max(0, i * 0.1 - 2.0)), md=3.0) for i in range(80)]
        ev = [{"t": 2.0, "ev": "world", "name": "cut_in_start", "id": "cutter"}]
        chk = [{"id": "s", "type": "stops_clear", "after": {"type": "world", "name": "cut_in_start"}}]
        r = evaluate("X1", chk, make_rec(tele_frames([{}] * 80), truth, ev))
        self.assertEqual(r["checks"][0]["status"], "PASS", r["checks"])
        self.assertEqual(r["metrics"]["world_events"][0]["name"], "cut_in_start")
        crash = [tf(i * 0.1, collision="cutter" if i == 30 else None) for i in range(80)]
        r = evaluate("X1", chk, make_rec(tele_frames([{}] * 80), crash, ev))
        self.assertEqual(r["checks"][0]["status"], "FAIL")
        r = evaluate("X1", chk, make_rec(tele_frames([{}] * 80), truth, []))
        self.assertEqual(r["checks"][0]["status"], "INCONCLUSIVE")

    def test_fake_still_never_passes(self):
        r = evaluate("E1", [{"id": "k", "type": "lane_keeping", "min_m": 1}],
                     make_rec(tele_frames([{}] * 900), [tf(i * 0.1) for i in range(900)], fake=True))
        self.assertEqual(r["verdict"], "SIM_ONLY")


class LaneCaseTest(unittest.TestCase):
    def _cfg(self, **mk):
        c = json.loads(json.dumps({k: v for k, v in CFG.items() if not k.startswith("_")}))
        c["markings"].update(mk)
        return c

    def test_markings_config_is_validated(self):
        from adas3d.config import ConfigError, validate
        validate(self._cfg())
        for bad in ({"brightness": 1.5}, {"edge_width_m": 0.0}, {"lane_style": "dotted"}, {"dash_m": 50}):
            with self.assertRaises(ConfigError, msg=bad):
                validate(self._cfg(**bad))

    def _marks_stats(self, **mk):
        from panda3d.core import GeomVertexReader, NodePath
        from adas3d import models3d
        n = models3d.make_road(RoadSpec(length=300.0), NodePath("t"), seed=1, marks=mk).find("**/marks")
        vd = n.node().getGeom(0).getVertexData()
        rows = vd.getNumRows()
        rd = GeomVertexReader(vd, "color")
        rd.setRow(0)
        col = rd.getData4()
        rv = GeomVertexReader(vd, "vertex")
        xs = []
        while not rv.isAtEnd() and len(xs) < 4:                 # first quad = left edge line
            xs.append(rv.getData3().x)
        return rows, col[0], max(xs) - min(xs)

    def test_marking_style_width_and_brightness_are_applied(self):
        dashed = self._marks_stats(lane_style="dashed")
        solid = self._marks_stats(lane_style="solid")
        self.assertNotEqual(dashed[0], solid[0])
        self.assertAlmostEqual(self._marks_stats(brightness=0.5)[1], 0.5, delta=0.005)
        self.assertAlmostEqual(self._marks_stats()[1], 0.93, delta=0.005)
        thin, wide = self._marks_stats(lane_width_m=0.1, edge_width_m=0.1), self._marks_stats(lane_width_m=0.4, edge_width_m=0.4)
        self.assertEqual(thin[0], wide[0])                         # same geometry count, only wider
        self.assertGreater(wide[2], thin[2])

    def test_lane_cases_defined(self):
        lib = build_library()
        for cid in ("L1", "L2R", "L2L", "L3R", "L3L", "L4"):
            self.assertIn(cid, lib)
            self.assertEqual(lib[cid].scene.obstacles, [])
        self.assertGreaterEqual(lib["L1"].duration_s, 60)
        self.assertIsNone(lib["L1"].scene.road.curve)
        self.assertGreater(lib["L2R"].scene.road.curve[2], 0)
        self.assertLess(lib["L2L"].scene.road.curve[2], 0)
        self.assertEqual((lib["L3R"].scene.start_offset_m, lib["L3L"].scene.start_offset_m), (0.5, -0.5))
        self.assertNotEqual(lib["L4"].scene.steer_bias_deg, 0.0)
        self.assertEqual(lib["L4"].scene.to_dict()["steer_bias_deg"], lib["L4"].scene.steer_bias_deg)

    def test_steering_bias_makes_the_car_drift_but_zero_bias_does_not(self):
        v0 = VehicleModel(CFG)
        v0.reset(0.0)
        run_steps(v0, T(), 5.0)
        self.assertAlmostEqual(v0.s.x, 0.0, places=6)
        vb = VehicleModel(CFG)
        vb.reset(0.0, steer_bias_deg=0.5)                          # + = left = -x
        run_steps(vb, T(), 5.0)
        self.assertLess(vb.s.x, -0.5)
        vb.reset(0.0)                                              # reset clears the bias
        run_steps(vb, T(), 2.0)
        self.assertAlmostEqual(vb.s.x, 0.0, places=6)

    def test_convergence_metric_and_check(self):
        truth = [tf(i * 0.1, lat=0.5 * math.exp(-i * 0.1 / 2.0)) for i in range(450)]
        rec = make_rec(tele_frames([{}] * 450), truth)
        chk = [{"id": "c", "type": "lane_converge", "max_s": 10.0}]
        r = evaluate("L3R", chk, rec)
        self.assertEqual(r["checks"][0]["status"], "PASS", r["checks"])
        self.assertAlmostEqual(r["metrics"]["initial_offset_m"], 0.5, places=3)
        self.assertTrue(1.5 < r["metrics"]["convergence_s"] < 2.2)            # ln(0.5/0.2)*2 = 1.83 s
        r = evaluate("L3R", [{"id": "c", "type": "lane_converge", "max_s": 1.0}], rec)
        self.assertEqual(r["checks"][0]["status"], "FAIL")
        stuck = [tf(i * 0.1, lat=0.5) for i in range(450)]
        r = evaluate("L3R", chk, make_rec(tele_frames([{}] * 450), stuck))
        self.assertEqual(r["checks"][0]["status"], "FAIL")
        centred = [tf(i * 0.1, lat=0.02) for i in range(450)]
        r = evaluate("L3R", chk, make_rec(tele_frames([{}] * 450), centred))
        self.assertEqual(r["checks"][0]["status"], "INCONCLUSIVE")

    def test_steady_offset_check_gives_signed_drift(self):
        chk = [{"id": "s", "type": "steady_offset", "max_m": 0.3}]
        drift = [tf(i * 0.1, lat=-0.4) for i in range(600)]
        r = evaluate("L4", chk, make_rec(tele_frames([{}] * 600), drift))
        self.assertEqual(r["checks"][0]["status"], "FAIL")
        self.assertAlmostEqual(r["metrics"]["steady_mean_offset_m"], -0.4, places=3)
        ok = [tf(i * 0.1, lat=0.05) for i in range(600)]
        self.assertEqual(evaluate("L4", chk, make_rec(tele_frames([{}] * 600), ok))["checks"][0]["status"], "PASS")
        short = [tf(i * 0.1, lat=0.0) for i in range(30)]
        self.assertEqual(evaluate("L4", chk, make_rec(tele_frames([{}] * 30), short))["checks"][0]["status"], "INCONCLUSIVE")


class PortPickTest(unittest.TestCase):
    class P:
        def __init__(self, dev, vid=None, desc=""):
            self.device, self.vid, self.description = dev, vid, desc

    def test_prefers_esp32_then_usb_then_first(self):
        from adas3d.usb_reader import pick_port
        P = self.P
        self.assertEqual(pick_port([P("COM1"), P("COM7", 0x1A86), P("COM9", 0x303A)]), "COM9")
        self.assertEqual(pick_port([P("COM1"), P("COM7", 0x1A86)]), "COM7")
        self.assertEqual(pick_port([P("COM4"), P("COM3")]), "COM3")
        self.assertEqual(pick_port([P("COM3", None, "Standard Serial over Bluetooth link")]), None)
        self.assertIsNone(pick_port([]))


class LatencyMarksTest(unittest.TestCase):
    def _rec(self, stop_phase_t=3.0, pwm0_t=3.2, v_zero_t=3.3, with_gap=True):
        tele, truth = [], []
        for i in range(60):
            t = i * 0.1
            d = {"mode": "AUTO", "speed": 100, "drive": 1, "servo": 90, "adasPhase": "CLEAR", "pwmApplied": 255,
                 "seq": i, "ms": 1000 + i * 100}
            if t >= stop_phase_t - 1e-9:
                d["adasPhase"] = "STOP"
            if t >= pwm0_t - 1e-9:
                d.update(pwmApplied=0, drive=0)
            tele.append((t, d))
        for i in range(600):
            t = i * 0.01
            truth.append(tf(t, v=0.0 if t >= v_zero_t - 1e-9 else 8.0, gap=(15.0 if (with_gap and t >= 2.5) else 40.0)))
        return make_rec(tele, truth)

    def test_four_marks_and_esp_ids(self):
        m = compute_metrics(self._rec())["latency_marks"]
        self.assertAlmostEqual(m["T0_gap_below_threshold"], 2.5, places=2)
        self.assertAlmostEqual(m["T1_adasPhase_STOP"], 3.0, places=2)
        self.assertAlmostEqual(m["T2_pwmApplied_0"], 3.2, places=2)
        self.assertAlmostEqual(m["T3_sim_speed_0"], 3.3, places=2)
        self.assertAlmostEqual(m["T3_minus_T2_s"], 0.1, places=2)
        self.assertEqual((m["esp_T1"]["seq"], m["esp_T1"]["ms"]), (30, 4000))
        self.assertEqual((m["esp_T2"]["seq"], m["esp_T2"]["pwmApplied"]), (32, 0))
        self.assertIsNotNone(m["esp_at_T3"])
        json.dumps(m)

    def test_missing_marks_are_none_not_guessed(self):
        m = compute_metrics(self._rec(stop_phase_t=99.0, pwm0_t=99.0, v_zero_t=99.0, with_gap=False))["latency_marks"]
        for k in ("T0_gap_below_threshold", "T1_adasPhase_STOP", "T2_pwmApplied_0", "T3_sim_speed_0", "T3_minus_T0_s"):
            self.assertIsNone(m[k], k)

    def test_pwm_zero_before_motion_is_not_t2(self):
        rec = self._rec(stop_phase_t=99.0, pwm0_t=99.0)
        rec.tele = [(t, dict(d, pwmApplied=0, drive=0)) if t < 0.5 else (t, d) for t, d in rec.tele]
        m = compute_metrics(rec)["latency_marks"]
        self.assertIsNone(m["T2_pwmApplied_0"])


class LibraryTest(unittest.TestCase):
    def test_new_cases_exist_and_all_check_types_known(self):
        lib = build_library({"ahead": 50.0, "speed": 3.0, "block": "both"})
        for cid in ("E1", "D1", "X1", "V1", "V2", "D_USER", "A2", "A3", "A4"):
            self.assertIn(cid, lib)
        for s in lib.values():
            for c in s.checks:
                self.assertIn(c["type"], CHECKS, (s.id, c))
        self.assertNotIn("D_USER", build_library())

    def test_scene_content(self):
        lib = build_library()
        e1 = lib["E1"]
        self.assertEqual(e1.scene.start_lane, 1)
        self.assertEqual(e1.scene.obstacles, [])
        self.assertIsNotNone(e1.scene.road.curve)
        self.assertGreaterEqual(e1.duration_s, 60)
        self.assertLessEqual(e1.duration_s, 120)
        x1 = lib["X1"].scene.obstacles
        self.assertTrue(any(o.cut for o in x1))
        self.assertTrue({"left_block", "right_block"} <= {o.id for o in x1})
        self.assertEqual([s["vision"] for s in lib["V1"].steps if "vision" in s], ["freeze", "normal"])
        self.assertEqual([s["vision"] for s in lib["V2"].steps if "vision" in s], ["black", "normal"])
        # mirrored avoidance cases and a runway long enough to hold the new lane
        self.assertEqual({o.lane for o in lib["A2"].scene.obstacles}, {1, 2})
        self.assertEqual({o.lane for o in lib["A3"].scene.obstacles}, {0, 1})
        self.assertGreaterEqual(lib["A2"].duration_s, 50)
        self.assertEqual(lib["A2"].target_lane, "keep_new")

    def test_obstacle_ahead_and_speed_are_adjustable(self):
        lib = build_library({"ahead": 33.0, "speed": 1.5, "kind": "truck", "block": "left"})
        o = {x.id: x for x in lib["D_USER"].scene.obstacles}
        self.assertEqual((o["front"].ahead_m, o["front"].speed, o["front"].kind), (33.0, 1.5, "truck"))
        self.assertIn("left_block", o)
        self.assertNotIn("right_block", o)

    def test_scene_truth_is_not_given_to_the_pi_side(self):
        ws = (ROOT / "adas3d" / "ws_commander.py").read_text(encoding="utf-8")
        for banned in ("from .world", "import world", "from .vehicle", "import vehicle", "from .scenario"):
            self.assertNotIn(banned, ws)


# ------------------------------------------------------------------- runner behaviour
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


def rtele(n, t_rx=None, **kw):
    d = {"mode": "AUTO", "speed": 100, "drive": 0, "servo": 90, "servoTarget": 90, "adasPhase": "CLEAR",
         "demoEnabled": True, "demoStopLatched": False, "boot": 5, "seq": n, "usbProto": 1}
    d.update(kw)
    return Telemetry(d=d, t_rx=clock.now() if t_rx is None else t_rx, fake=False, n=n)


def runner_for(case):
    scn = build_library()[case]
    w = World(scn.scene)
    v = VehicleModel(CFG)
    v.reset(w.road.lane_center(scn.scene.start_lane))
    r = Runner(CFG, None, StubWs(), None, Path(tempfile.mkdtemp()), fake=False)
    r.start(scn, w, v)
    return r, scn, w, v


def rtick(r, w, v, t):
    tr = w.truth(0, v.s.x, v.s.y, v.s.psi, 0, 4.5, 1.8)
    r.tick(clock.now(), t, tr, 0.0, 0.0, False)


class RunnerExtTest(unittest.TestCase):
    def test_stale_data_warns_before_the_run_is_invalidated(self):
        r, scn, w, v = runner_for("E1")
        rtick(r, w, v, rtele(1))
        rtick(r, w, v, rtele(2, t_rx=clock.now() - 0.22))          # > 200 ms warn, < 300 ms loss
        self.assertEqual(r.state, "RUNNING")
        self.assertTrue(any(e["ev"] == "stale" for e in r._events))
        self.assertTrue(any("CẢNH BÁO" in m and "cũ" in m for m in r.messages))
        rtick(r, w, v, rtele(3, t_rx=clock.now() - 0.25))          # same episode: only one event
        self.assertEqual(sum(e["ev"] == "stale" for e in r._events), 1)
        rtick(r, w, v, rtele(4))                                   # fresh again
        rtick(r, w, v, rtele(5, t_rx=clock.now() - 0.22))          # new episode
        self.assertEqual(sum(e["ev"] == "stale" for e in r._events), 2)
        rtick(r, w, v, rtele(6, t_rx=clock.now() - 2.0))           # lost: run is invalid, STOP sent
        self.assertEqual(r.result["verdict"], "INVALID")
        self.assertIn("STOP", r.ws.sent)
        self.assertEqual(r.result["metrics"]["stale_events"], 2)

    def test_vision_step_calls_camera_and_is_logged(self):
        r, scn, w, v = runner_for("V1")
        calls = []
        r.vision_cb = calls.append
        r.t0 -= 12.5
        rtick(r, w, v, rtele(1))
        self.assertEqual(calls, ["freeze"])
        self.assertTrue(any(e["ev"] == "vision" and e["mode"] == "freeze" for e in r._events))
        r.t0 -= 8.0
        rtick(r, w, v, rtele(2))
        self.assertEqual(calls, ["freeze", "normal"])
        r.finish_by_user()
        self.assertEqual(calls[-1], "normal")                      # camera always restored at the end

    def test_world_events_are_recorded_for_scoring(self):
        r, scn, w, v = runner_for("X1")
        rtick(r, w, v, rtele(1))
        r.world_events(clock.now(), [{"name": "cut_in_start", "id": "cutter"}])
        self.assertTrue(any(e["ev"] == "world" and e["name"] == "cut_in_start" for e in r._events))

    def test_collision_event_and_latency_file(self):
        scn = build_library()["A4"]
        w = World(scn.scene)
        v = VehicleModel(CFG)
        v.reset(w.road.lane_center(1))
        r = Runner(CFG, None, StubWs(), None, Path(tempfile.mkdtemp()), fake=False)
        r.start(scn, w, v)
        v.s.y, v.s.x = w.obstacles[0].y, w.obstacles[0].x
        rtick(r, w, v, rtele(1))
        self.assertEqual(r.state, "DONE")
        ev = [e for e in r._events if e["ev"] == "COLLISION"]
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["id"], w.obstacles[0].id)
        self.assertIsNotNone(r.result["metrics"]["collision"])
        self.assertTrue((Path(r.result["log_dir"]) / "latency.json").exists())
        self.assertIn("T3_sim_speed_0", json.loads((Path(r.result["log_dir"]) / "latency.json").read_text(encoding="utf-8")))

    def test_result_contains_metrics_table(self):
        r, scn, w, v = runner_for("E1")
        rtick(r, w, v, rtele(1))
        r.finish_by_user()
        self.assertIn("metrics", r.result)
        self.assertIn("lane_change", r.result["metrics"])
        self.assertTrue(any("Va chạm" in m for m in r.messages))


if __name__ == "__main__":
    unittest.main()
