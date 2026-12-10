"""REAL driving flow, compatible with ESP32 rev54 (phone-page commands).

 * "phone" mode (default): the app only reads USB and builds the scene. ZERO network commands, ever.
 * "laptop" mode: the app sends the phone page's commands straight to the ESP32 WebSocket
   (DRIVE,F + KEEP / DRIVE,S / STEER / MODE,AUTO|MANUAL / STOP). The Pi is not involved in the app.
Layer A: pure logic. Layer B: the real App (headless Panda + Tk) with --mock (real WebSocket to a mock ESP32 on
localhost, mock USB telemetry feeding the virtual car). Nothing here touches hardware or COM7.
"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adas3d import clock  # noqa: E402
from adas3d.app import App, build_parser  # noqa: E402
from adas3d.drive_control import ControlOut, DriveController  # noqa: E402
from adas3d.esp_driver import EspDriver  # noqa: E402

CTL = dict(level_default=100, level_min=20, level_max=100, steer_tap=0.0, steer_hold_delay_s=0.0, steer_ramp_per_s=1.0,
           steer_limit=1.0, steer_return_per_s=1000.0, key_repeat_guard_s=1.2)


# =========================================================== A. pure logic
class DriveControllerTest(unittest.TestCase):
    def setUp(self):
        self.d = DriveController({"control": CTL})

    def test_throttle_zero_unless_held_release_immediate(self):
        self.assertEqual(self.d.output().throttle, 0)
        self.assertTrue(self.d.throttle_down(0.0))
        self.assertEqual(self.d.output().throttle, 100)
        self.d.throttle_up(0.1)
        o = self.d.output()
        self.assertEqual((o.throttle, o.held), (0, False))

    def test_steer_grows_from_zero_like_the_phone_page_and_release_is_zero(self):
        self.d.steer_key(+1, True, 0.0)
        self.assertEqual(self.d.output().steer, 0.0)
        t = 0.0
        for _ in range(50):
            t += 0.01
            self.d.tick(0.01, t)
        self.assertAlmostEqual(self.d.output().steer, 0.5, places=2)           # 0.5 s at 90 deg/s = 45 deg
        for _ in range(100):
            t += 0.01
            self.d.tick(0.01, t)
        self.assertEqual(self.d.output().steer, 1.0)                           # capped at 90 deg
        self.d.steer_key(+1, False, t)
        self.d.tick(0.01, t + 0.01)
        self.assertEqual(self.d.output().steer, 0.0)

    def test_assist_switch_never_changes_throttle(self):
        self.d.set_assist(True)
        o = self.d.output()
        self.assertEqual((o.throttle, o.held, o.assist), (0, False, True))

    def test_forced_clears_need_release_and_new_press(self):
        for action in (lambda t: self.d.stop(t), lambda t: self.d.focus_lost(t), lambda t: self.d.link_down(t),
                       lambda t: self.d.link_up(t), lambda t: self.d.close(t)):
            d = self.d = DriveController({"control": CTL})
            d.throttle_down(0.0)
            d.steer_key(-1, True, 0.0)
            action(1.0)
            o = d.output()
            self.assertEqual((o.throttle, o.held, o.steer), (0, False, 0.0))
            self.assertFalse(d.throttle_down(1.05, "key"))                     # auto-repeat of the old press: ignored
            d.throttle_up(1.1)
            self.assertTrue(d.throttle_down(1.2, "key"))

    def test_mouse_press_after_forced_clear_is_a_new_press(self):
        self.d.throttle_down(0.0)
        self.d.link_down(1.0)
        self.assertTrue(self.d.throttle_down(1.1, "mouse"))


class EspDriverTest(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.e = EspDriver(self.sent.append)

    def out(self, **kw):
        return ControlOut(**kw)

    def test_press_release_commands(self):
        self.e.apply(self.out(throttle=100, held=True), 0.0)
        self.assertEqual(self.sent, ["SPEED,100", "DRIVE,F"])
        self.e.apply(self.out(throttle=100, held=True), 0.1)
        self.assertEqual(self.sent, ["SPEED,100", "DRIVE,F"])                  # no repeat; KEEP is the socket thread's job
        self.e.apply(self.out(), 0.2)
        self.assertEqual(self.sent[-1], "DRIVE,S")

    def test_assist_toggle_sends_only_mode_never_drive(self):
        self.e.apply(self.out(assist=True), 0.0)
        self.e.apply(self.out(assist=False), 0.1)
        self.assertEqual(self.sent, ["MODE,AUTO", "MODE,MANUAL"])

    def test_first_frame_without_assist_sends_nothing(self):
        self.e.apply(self.out(), 0.0)
        self.assertEqual(self.sent, [])

    def test_steer_angle_and_release(self):
        self.e.apply(self.out(steer=0.5, steer_override=True), 0.0)
        self.e.apply(self.out(steer=0.51, steer_override=True), 0.01)         # < 30 ms later: coalesced
        self.e.apply(self.out(steer=0.6, steer_override=True), 0.05)
        self.e.apply(self.out(), 0.06)
        self.assertEqual(self.sent, ["STEER,45", "STEER,54", "STEER,0"])
        self.e.apply(self.out(steer=-1.0, steer_override=True), 0.2)
        self.assertEqual(self.sent[-1], "STEER,-90")

    def test_level_change_while_held(self):
        self.e.apply(self.out(throttle=100, held=True), 0.0)
        self.e.apply(self.out(throttle=60, held=True), 0.1)
        self.assertEqual(self.sent[-1], "SPEED,60")

    def test_release_all_orders_release_then_stop(self):
        self.e.apply(self.out(throttle=100, held=True, steer=0.5, steer_override=True), 0.0)
        self.sent.clear()
        self.e.release_all()
        self.assertEqual(self.sent, ["DRIVE,S", "STEER,0", "STOP"])


# =========================================================== B. real app flow (mock ESP32)
DRIVEISH = ("DRIVE", "KEEP", "STEER", "SPEED", "MODE", "STOP")


class AppFlowBase(unittest.TestCase):
    ARGS = ["--mock", "--offscreen"]

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()

    def make_app(self, extra=()):
        app = App(build_parser().parse_args(self.ARGS + list(extra)))
        app.focus_override = True
        app.monitor.ask = lambda *a, **k: True
        app.runner.log_dir = Path(self.tmp)
        self.app = app
        self.addCleanup(app.quit)
        return app

    def pump(self, sec):
        end = time.time() + sec
        while time.time() < end:
            self.app._tick()
            time.sleep(0.004)

    def wait(self, cond, sec=3.0):
        end = time.time() + sec
        while time.time() < end:
            self.app._tick()
            if cond():
                return True
            time.sleep(0.004)
        return False

    def car(self):
        return self.app.mock_server.car

    def cmds(self, since=0):
        return [c for _, c in self.car().commands[since:]]

    def laptop(self):
        app = self.make_app()
        self.assertTrue(self.wait(lambda: app._tele() is not None, 3))
        app.monitor.mode_var.set("laptop")
        app.set_drive_mode("laptop")
        app.toggle_ws()                                         # "Kết nối ESP32"
        self.assertTrue(self.wait(lambda: app.ws.connected, 4))
        self.pump(0.3)
        return app

    def select_case(self, cid):
        m = self.app.monitor
        m.cmb.current(m.ids.index(cid))
        m._sel()
        self.pump(0.2)
        self.app.reset_scene()
        self.assertTrue(self.app.scene_ok, self.app.runner.messages[-3:])


class PhoneModeTest(AppFlowBase):
    def test_phone_mode_is_the_default_and_sends_zero_network_commands_for_the_whole_life(self):
        app = self.make_app()
        self.assertEqual(app.drive_mode, "phone")
        self.assertIsNone(app.ws)
        self.pump(0.8)
        for cid in ("D1", "E1", "A2"):                          # choose case + Reset scene
            self.select_case(cid)
        app.start_case()                                        # Start
        self.assertEqual(app.runner.state, "RUNNING")
        app.runner.t0 -= 40                                     # every timed scenario step "fires"
        self.pump(0.6)
        app.throttle(True)                                      # UI presses are inert in phone mode
        app.steer(+1, True)
        app.set_assist(True)
        self.pump(0.3)
        app.do_stop()                                           # STOP button: cannot send, tells the user to use the phone
        app.focus_override = False                              # focus loss
        self.pump(0.5)
        app.focus_override = True
        self.pump(0.2)
        self.assertEqual(app.vehicle.s.distance, 0.0)
        app.quit()                                              # close
        self.assertIsNone(app.ws)
        self.assertEqual(self.car().connections, 0)             # no socket ever opened
        self.assertEqual(self.car().commands, [])               # not one command
        self.assertTrue(any("KHÔNG gửi STOP" in m or "không gửi" in m.lower() for m in app.runner.messages))

    def test_phone_drive_moves_virtual_car_from_usb_telemetry_only(self):
        app = self.make_app()
        self.pump(0.5)
        c = self.car()
        c.on_command("DRIVE,F", clock.now())                    # the phone page drives the (mock) ESP32
        for _ in range(100):
            if app.vehicle.s.v > 2.0:
                break
            c.on_command("KEEP", clock.now())
            self.pump(0.05)
        self.assertGreater(app.vehicle.s.v, 2.0)
        self.assertEqual(app.ws, None)
        c.on_command("DRIVE,S", clock.now())
        self.assertTrue(self.wait(lambda: app.vehicle.s.v == 0.0, 2.0))

    def test_usb_loss_freezes_virtual_car_and_reports_data_loss(self):
        app = self.make_app()
        self.pump(0.4)
        c = self.car()
        c.on_command("DRIVE,F", clock.now())
        for _ in range(60):
            c.on_command("KEEP", clock.now())
            self.pump(0.03)
            if app.vehicle.s.v > 2.0:
                break
        self.assertGreater(app.vehicle.s.v, 2.0)
        c.frozen = True                                         # USB telemetry stops while the car still "drives"
        end = time.time() + 1.0
        while time.time() < end:
            c.on_command("KEEP", clock.now())
            self.pump(0.03)
        snap = app._ctrl_snapshot(app._tele(), not app._fresh())
        self.assertFalse(snap["esp_fresh"])
        self.assertIsNone(snap["esp_pwm"])                      # "chưa có dữ liệu", not a guess
        self.assertEqual(app.vehicle.s.v, 0.0)                  # frozen
        self.assertTrue(any("MẤT TELEMETRY" in m for m in app.runner.messages))

    def test_real_tab_has_no_pi_button_or_port_8765(self):
        src = (Path(__file__).resolve().parent.parent / "adas3d" / "monitor.py").read_text(encoding="utf-8")
        self.assertNotIn("Kết nối Pi", src)
        for f in ("app.py", "monitor.py", "ws_commander.py", "runner.py"):
            self.assertNotIn("8765", (Path(__file__).resolve().parent.parent / "adas3d" / f).read_text(encoding="utf-8"))
        cfg = (Path(__file__).resolve().parent.parent / "config" / "config.toml").read_text(encoding="utf-8")
        self.assertNotIn("8765", cfg)
        self.assertIn("ws://192.168.4.1:81/", cfg)


class LaptopModeTest(AppFlowBase):
    def test_connecting_sends_no_drive_command(self):
        self.laptop()
        self.assertEqual(self.cmds(), [])
        self.assertEqual(self.car().connections, 1)

    def test_assist_on_at_zero_throttle_sends_only_mode_and_keeps_car_still(self):
        app = self.laptop()
        app.set_assist(True)
        self.pump(1.0)
        self.assertEqual(self.cmds(), ["MODE,AUTO"])
        self.assertEqual(app.vehicle.s.distance, 0.0)
        self.assertEqual(self.car().drive, 0)
        self.assertEqual(app.drive.output().throttle, 0)
        app.set_assist(False)
        self.pump(0.2)
        self.assertEqual(self.cmds(), ["MODE,AUTO", "MODE,MANUAL"])

    def test_hold_sends_drive_f_and_keep_release_sends_drive_s_and_keep_stops(self):
        app = self.laptop()
        app.throttle(True)
        self.assertTrue(self.wait(lambda: self.cmds().count("KEEP") >= 3, 3))
        self.assertEqual(self.cmds()[:2], ["SPEED,100", "DRIVE,F"])
        self.assertTrue(self.wait(lambda: app.vehicle.s.v > 2.0, 3))
        n_keep = self.cmds().count("KEEP")
        app.throttle(False)
        self.pump(0.05)
        self.assertEqual([c for c in self.cmds() if c.startswith("DRIVE")], ["DRIVE,F", "DRIVE,S"])
        self.assertEqual(self.car().drive, 0)
        self.pump(0.8)
        self.assertLessEqual(self.cmds().count("KEEP") - n_keep, 1)         # KEEP stopped with the release
        self.assertTrue(self.wait(lambda: app.vehicle.s.v == 0.0, 2.0))

    def test_arrows_send_steer_while_held_and_zero_on_release(self):
        app = self.laptop()
        app.steer(+1, True)
        self.pump(0.5)
        app.steer(+1, False)
        self.pump(0.1)
        st = [c for c in self.cmds() if c.startswith("STEER")]
        angles = [int(c.split(",")[1]) for c in st]
        self.assertEqual(angles[-1], 0)
        self.assertGreater(max(angles), 20)
        self.assertEqual(angles, sorted(angles[:-1]) + [0])                  # grows monotonically, then 0
        self.assertTrue(self.wait(lambda: self.car().wheel == 0, 1.0))

    def test_focus_loss_while_holding_clears_and_does_not_restart(self):
        app = self.laptop()
        app.throttle(True)
        self.assertTrue(self.wait(lambda: app.vehicle.s.v > 1.0, 3))
        app.focus_override = False
        self.assertTrue(self.wait(lambda: not app.drive.held, 1.0))
        self.assertTrue(self.wait(lambda: "STOP" in self.cmds(), 1.0))
        self.assertIn("DRIVE,S", self.cmds())
        self.assertTrue(self.wait(lambda: app.vehicle.s.v == 0.0, 2.0))
        app.focus_override = True
        n = len(self.car().commands)
        app.throttle(True, "key")                                            # auto-repeat of the old press
        self.pump(0.6)
        self.assertFalse(app.drive.held)
        self.assertNotIn("DRIVE,F", self.cmds(n))
        self.assertEqual(app.vehicle.s.v, 0.0)
        app.throttle(False, "key")
        app.throttle(True, "key")
        self.assertTrue(self.wait(lambda: app.vehicle.s.v > 1.0, 3))

    def test_connection_loss_while_holding_then_reconnect_never_replays_throttle(self):
        app = self.laptop()
        app.throttle(True)
        self.assertTrue(self.wait(lambda: app.vehicle.s.v > 1.0, 3))
        sid0 = app.ws.session
        n = len(self.car().commands)
        self.app.mock_server.drop_next = True
        self.assertTrue(self.wait(lambda: not app.drive.held, 2.0))
        self.assertTrue(self.wait(lambda: app.ws.connected and app.ws.session != sid0, 6.0))
        self.assertEqual(self.car().stop_reason, "WS_DISCONNECT")             # firmware behaviour mirrored by the mock
        self.pump(1.0)
        after = self.cmds(n)
        self.assertNotIn("DRIVE,F", after)                                   # nothing replayed
        self.assertNotIn("KEEP", after)
        self.assertTrue(self.wait(lambda: app.vehicle.s.v == 0.0, 2.0))
        app.throttle(True)                                                   # press anew works
        self.assertTrue(self.wait(lambda: app.vehicle.s.v > 1.0, 3))

    def test_start_reset_and_case_select_never_move_the_motor(self):
        app = self.laptop()
        n = len(self.car().commands)
        for cid in ("D1", "A2", "E1"):
            self.select_case(cid)
        app.start_case()
        self.assertEqual(app.runner.state, "RUNNING")
        app.runner.t0 -= 40
        self.pump(1.5)
        self.assertEqual(self.cmds(n), [])                                   # not one DRIVE/KEEP/SPEED/STEER/MODE
        self.assertEqual(app.vehicle.s.distance, 0.0)
        self.assertTrue(any(e["ev"] == "cmd_blocked" for e in app.runner._events))
        self.assertFalse(any(e["ev"] == "cmd" for e in app.runner._events))
        app.finish_case()

    def test_leaving_laptop_mode_releases_and_stops_before_disconnect(self):
        app = self.laptop()
        app.throttle(True)
        self.assertTrue(self.wait(lambda: app.vehicle.s.v > 1.0, 3))
        app.monitor.mode_var.set("phone")
        app.set_drive_mode("phone")
        tail = self.cmds()[-4:]
        self.assertEqual([c for c in tail if c != "KEEP"][-2:], ["DRIVE,S", "STOP"])
        self.assertTrue(self.wait(lambda: self.car().disconnects == 1, 2.0))
        self.assertEqual(self.car().drive, 0)

    def test_closing_the_app_releases_and_stops(self):
        app = self.laptop()
        app.throttle(True)
        self.assertTrue(self.wait(lambda: app.vehicle.s.v > 1.0, 3))
        app.quit()
        c = [x for x in self.cmds() if x != "KEEP"]
        self.assertEqual(c[-2:], ["DRIVE,S", "STOP"])

    def test_control_log_has_time_session_and_sequence(self):
        app = self.laptop()
        app.throttle(True)
        self.pump(0.5)
        app.throttle(False)
        self.pump(0.2)
        recs = [json.loads(x) for x in Path(app.control_log.path).read_text(encoding="utf-8").splitlines()]
        tx = [r for r in recs if r.get("dir") == "tx"]
        self.assertTrue(tx)
        self.assertTrue(all("wall" in r and "t" in r and r["sid"] == app.ws.session and isinstance(r["seq"], int) for r in tx))
        self.assertEqual([r["seq"] for r in tx], sorted(r["seq"] for r in tx))
        self.assertIn("DRIVE,F", [r["cmd"] for r in tx])

    def test_stale_usb_while_socket_ok_is_reported_separately(self):
        app = self.laptop()
        app.throttle(True)
        self.assertTrue(self.wait(lambda: app.vehicle.s.v > 2.0, 3))
        self.car().frozen = True
        self.assertTrue(self.wait(lambda: not app._ctrl_snapshot(app._tele(), not app._fresh())["esp_fresh"], 2.0))
        self.pump(0.1)
        snap = app._ctrl_snapshot(app._tele(), not app._fresh())
        self.assertEqual(app.vehicle.s.v, 0.0)
        self.assertTrue(app.ws.connected)                                    # the control socket is a different status


class FakeFlowTest(AppFlowBase):
    ARGS = ["--fake", "--offscreen"]

    def test_fake_opens_no_hardware_connection_and_moves_only_the_virtual_car(self):
        app = self.make_app()
        self.pump(0.5)
        self.assertIsNone(app.ws)
        self.assertIsNone(app.mock_server)
        app.throttle(True)
        self.assertTrue(self.wait(lambda: app.vehicle.s.v > 1.0, 3))
        app.throttle(False)
        self.assertTrue(self.wait(lambda: app.vehicle.s.v == 0.0, 2))
        self.assertIsNone(app.ws)

    def test_fake_scripted_avoidance_off_by_default(self):
        app = self.make_app()
        self.assertFalse(app.runner.scripted_cmds)
        self.pump(0.4)
        self.select_case("M1")
        app.start_case()
        app.runner.t0 -= 5
        self.pump(0.5)
        self.assertEqual(app.vehicle.s.distance, 0.0)
        self.assertIsNone(app.ws)
        app.finish_case()

    def test_fake_scripted_opt_in_acts_on_virtual_car_only(self):
        app = self.make_app(["--fake-scripted"])
        self.assertTrue(app.runner.scripted_cmds)
        self.pump(0.4)
        self.select_case("M1")
        app.start_case()
        app.runner.t0 -= 5
        self.assertTrue(self.wait(lambda: app.vehicle.s.distance > 0.2, 3))
        self.assertIsNone(app.ws)
        app.finish_case()


if __name__ == "__main__":
    unittest.main()
