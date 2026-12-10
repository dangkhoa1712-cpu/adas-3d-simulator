"""Main application: Panda3D camera window + Tk monitor, driven from one loop.

Threads: USB reader, WebSocket/KEEP (own asyncio loop). The loop only reads their latest data.
Startup state: nothing is sent, no motor command, no firmware action.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import tkinter as tk
from pathlib import Path

from . import clock, cruise
from .drive_control import ControlOut, DriveController
from .camera_view import CameraScene
from .config import ROOT, load_config
from .fake_telemetry import FakeEsp
from .monitor import Monitor
from .report import build_report
from .runner import DONE, IDLE, RUNNING, Runner
from .scenario import build_library
from .control_log import ControlLog
from .esp_driver import EspDriver
from .mock_esp import MockEspCar, MockEspServer
from .usb_reader import UsbReader
from .vehicle import VehicleModel
from .world import World
from .ws_commander import WsCommander


def _dpi_aware():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:  # noqa: BLE001
            pass


class App:
    def __init__(self, args):
        _dpi_aware()
        self.cfg = load_config(args.config)
        if args.port:
            self.cfg["usb"]["port"] = args.port
        if getattr(args, "ws", None):
            self.cfg["websocket"]["url"] = args.ws
        if getattr(args, "fake_scripted", False):
            self.cfg.setdefault("fake", {})["scripted_cmds"] = True
        if args.fullscreen:
            self.cfg["camera"]["fullscreen"] = True
        self.fake = bool(args.fake or self.cfg["run"].get("fake_telemetry"))
        self.mock = bool(getattr(args, "mock", False)) and not self.fake     # REAL code path with a mock ESP32 (WebSocket + USB telemetry)
        self.args = args
        front = None
        if getattr(args, "front_ahead", None) is not None or getattr(args, "front_speed", None) is not None \
                or getattr(args, "block", None):
            front = {"ahead": args.front_ahead if args.front_ahead is not None else 60.0,
                     "speed": args.front_speed if args.front_speed is not None else 0.0,
                     "kind": args.front_kind, "block": args.block or "none"}
        self.lib = build_library(front)
        self.selected = "M1"
        first = self.lib[self.selected]
        self.world = World(first.scene)
        self.vehicle = VehicleModel(self.cfg)
        self.vehicle.reset(self.world.road.lane_center(first.scene.start_lane))
        self.scene_case = first.id
        self.cruise = None
        self.traffic_live = False     # True after Reset scene: obstacles already move before Start
        self.scene_ok = False         # becomes True only after Reset while stopped & centred
        self.trail: list = []
        self._quit = False
        self._frozen_msg = False

        # REAL has two ways to drive:
        #   "phone"  (default): the phone page drives; the app only reads USB and builds the scene. It opens NO
        #                       WebSocket and sends NOTHING (no KEEP/STOP/DRIVE), because rev54 stops the car when a
        #                       WebSocket disconnects.
        #   "laptop": the app sends the driver's controls straight to the ESP32 (ws://192.168.4.1:81/), exactly like
        #             the phone page does. The Pi only sends ASSIST,<phase>,<angle> to the ESP32 over UART.
        sv = self.cfg["servo"]
        self.drive = DriveController(self.cfg)
        self.drive_mode = "phone"
        self.mock_server = None
        self.ws = None
        self.control_log = None
        self.esp_driver = None
        self._truth = None
        self._last_applied = None
        self._link_was_open = False
        self._ws_epoch = 0
        self._ws_url = self.cfg["websocket"]["url"]
        if self.fake:
            self.fake_esp = FakeEsp((sv["left"], sv["center"], sv["right"]))
            self.source = self.fake_esp
        else:
            self.fake_esp = None
            if self.mock:
                car = MockEspCar((sv["left"], sv["center"], sv["right"]), sv["servo_high_turns"])
                self.mock_server = MockEspServer(car).start()
                self.source = car
                self._ws_url = self.mock_server.url
            else:
                self.source = UsbReader(self.cfg["usb"]["port"], self.cfg["usb"]["baud"])
        self.runner = Runner(self.cfg, self.source, None, self.fake_esp, ROOT / self.cfg["run"]["log_dir"],
                             self.fake, self.mock)

        self.camera = CameraScene(self.cfg, self.world, offscreen=args.offscreen)
        self.runner.vision_cb = self.camera.set_vision
        self.root = tk.Tk()
        self.monitor = Monitor(self.root, self, self.cfg, self.lib)
        self.monitor.fake_frame.pack_forget() if not self.fake else None
        if self.fake:
            self.monitor.show_drive_panel(True, fake=True)
        else:
            self.monitor.show_drive_panel(False)
        if getattr(args, "drive_mode", "phone") == "laptop" and not self.fake:
            self.monitor.mode_var.set("laptop")
            self.set_drive_mode("laptop")
        self.source.start()
        for w in self.cfg["_warnings"]:
            self.runner.msg("CẢNH BÁO CẤU HÌNH: " + w)
        self.runner.msg("Khởi động: KHÔNG gửi lệnh nào, KHÔNG mở WebSocket. USB chỉ nhận. " + ("CHẾ ĐỘ GIẢ." if self.fake else
                                                                      ("MOCK ESP32 (không phần cứng)." if self.mock else
                                                                       f"Cổng {self.cfg['usb']['port']} (auto = tự dò).")))
        self.root.bind_all("<KeyPress>", self._key_press)
        self.root.bind_all("<KeyRelease>", self._key_release)
        self._msg_idx = 0
        self.last = clock.now()
        self._last_render = 0.0
        self._last_mon = 0.0
        self.verdict_text, self.verdict_color = "", "#000"
        self._calib_warned = False

    # -------------------------------------------------------- operator actions
    def toggle_usb(self):
        if self.fake:
            return
        if self.source.status in ("open",) or (self.source._thread and self.source._thread.is_alive()):
            self.source.stop()
            self.runner.msg("Đã ngắt USB.")
        else:
            self.source.start()
            self.runner.msg("Đang kết nối USB...")

    # ------------------------------------------------------------ drive mode / ESP32 WebSocket
    def set_drive_mode(self, mode: str):
        """REAL only. 'phone' = read-only app. 'laptop' = app drives the ESP32 over WebSocket (after Kết nối ESP32)."""
        if self.fake or mode not in ("phone", "laptop") or mode == self.drive_mode:
            return
        if mode == "phone":
            self._leave_laptop_drive()
        self.drive_mode = mode
        self.monitor.show_drive_panel(mode == "laptop")
        self.runner.msg("Lái bằng LAPTOP: bấm 'Kết nối ESP32' rồi giữ ga." if mode == "laptop" else
                        "Lái bằng ĐIỆN THOẠI: app chỉ đọc USB, không gửi lệnh nào.")

    def _leave_laptop_drive(self):
        """Release throttle and stop BEFORE the socket closes (rev54 also stops the car on disconnect)."""
        now = clock.now()
        self.drive.close(now)
        if self.ws is not None and self.ws.connected and self.esp_driver is not None:
            self.esp_driver.release_all()
            time.sleep(0.15)
        if self.ws is not None:
            self.ws.disconnect()
        self.runner.ws = None

    def toggle_ws(self):
        """Kết nối ESP32 / Ngắt ESP32 (laptop drive mode only)."""
        if self.fake or self.drive_mode != "laptop":
            self.runner.msg("Chỉ dùng khi chọn 'Lái bằng laptop' (REAL).")
            return
        if self.ws is not None and self.ws.status in ("open", "connecting"):
            self.drive.close(clock.now())
            if self.ws.connected:
                self.esp_driver.release_all()
                time.sleep(0.15)
            self.ws.disconnect()
            self.runner.ws = None
            self.runner.msg("Đã ngắt kết nối ESP32 (đã nhả ga và STOP trước khi ngắt).")
            return
        if self.ws is None:
            pi_dir = ROOT / self.cfg["run"].get("log_dir", "logs")
            self.control_log = ControlLog(pi_dir)
            w = self.cfg["websocket"]
            self.ws = WsCommander(self._ws_url, w["keep_interval_ms"], w["connect_timeout_s"], log=self.control_log)
            self.esp_driver = EspDriver(self._ws_send)
        self.runner.ws = self.ws
        self.ws.connect()
        self.runner.msg(f"Đang kết nối ESP32 {self._ws_url} (cần Wi-Fi ADAS_Car)...")

    def _ws_send(self, cmd: str):
        if self.ws is not None and self.ws.connected:
            try:
                self.ws.send(cmd)
            except Exception as exc:  # noqa: BLE001
                self.runner.msg(f"Gửi lệnh lỗi {cmd}: {exc}")

    # ------------------------------------------------------------ driving (laptop mode -> ESP32; FAKE -> virtual car only)
    def _link_ok(self) -> bool:
        if self.fake:
            return True
        return self.drive_mode == "laptop" and bool(self.ws is not None and self.ws.connected)

    def throttle(self, down: bool, source: str = "mouse"):
        if not self.fake and self.drive_mode != "laptop":
            return                                    # phone mode: the laptop never drives
        now = clock.now()
        if down:
            if not self.drive.throttle_down(now, source, self._link_ok()):
                if self.drive.notice:
                    self.runner.msg(self.drive.notice)
            elif self.fake and self.fake_esp:
                self.fake_esp.unlatch()               # a fresh press after STOP is the release-then-press rule
        else:
            self.drive.throttle_up(now)
        self._push_control()

    def steer(self, direction: int, down: bool):
        if not self.fake and self.drive_mode != "laptop":
            return
        self.drive.steer_key(direction, down, clock.now())
        self._push_control()

    def set_assist(self, on: bool):
        if not self.fake and self.drive_mode != "laptop":
            return
        self.drive.set_assist(on)
        self._push_control()
        self.runner.msg("Hỗ trợ bám làn: " + ("BẬT (MODE,AUTO)" if on else "TẮT (MODE,MANUAL)")
                        + (" — FAKE: không có bám làn thật" if self.fake else ""))

    def set_level(self, pct: float):
        self.drive.set_level(pct)
        self._push_control()

    def _push_control(self):
        """laptop mode: send the commands the phone page would send. FAKE: apply to the virtual car only."""
        if self.fake:
            out = self.drive.output()
            self._apply_fake(out, self.drive.consume_stop())
            return
        if self.drive_mode != "laptop" or self.ws is None or self.esp_driver is None:
            self.drive.consume_stop()
            return
        out = self.drive.output()
        stop = self.drive.consume_stop()
        if not self.ws.connected:
            return
        now = clock.now()
        self.esp_driver.apply(out, now)
        if stop:
            self.esp_driver.stop()

    def _servo_target(self, steer: float) -> int:
        sv = self.cfg["servo"]
        sign = -1.0 if sv["servo_high_turns"] == "left" else 1.0        # steer + = right
        return int(round(sv["center"] + sign * max(-1.0, min(1.0, steer)) * (sv["right"] - sv["center"])))

    def _apply_fake(self, out, stop: bool):
        """FAKE: the driver's controls act on the fake ESP (virtual car) only."""
        f = self.fake_esp
        if f is None or self.cruise is not None:
            return
        if stop:
            f.do_stop()
            self._last_applied = None
            return
        key = out.key()
        if key == self._last_applied:
            return
        prev = self._last_applied
        self._last_applied = key
        if prev is None or prev[0] != out.throttle or prev[1] != out.held:
            f.set_drive(1 if out.held else 0, out.throttle if out.held else None)
        if prev is None or prev[2] != round(out.steer, 3):
            f.set_servo(self._servo_target(out.steer))

    def _key_press(self, e):
        k = e.keysym.lower()
        if k in ("space", "escape"):
            self.do_stop()
        elif k in ("up", "w"):
            self.throttle(True, "key")
        elif k in ("left", "a"):
            self.steer(-1, True)
        elif k in ("right", "d"):
            self.steer(+1, True)

    def _key_release(self, e):
        k = e.keysym.lower()
        if k in ("up", "w"):
            self.throttle(False, "key")
        elif k in ("left", "a"):
            self.steer(-1, False)
        elif k in ("right", "d"):
            self.steer(+1, False)

    def _tele(self):
        return self.source.latest()

    def _fresh(self):
        t = self._tele()
        return t is not None and clock.now() - t.t_rx <= self.cfg["usb"]["loss_timeout_ms"] / 1000.0

    def reset_scene(self):
        if self.runner.state == RUNNING:
            self.runner.msg("Đang chạy ca: kết thúc ca trước khi reset.")
            return
        t = self._tele()
        sc = self.cfg["servo"]["center"]
        if not self._fresh():
            self.runner.msg("Reset bị từ chối: chưa có telemetry hợp lệ để xác nhận xe đã dừng.")
            return
        if t.get("drive") != 0 or abs(t.get("servo", sc) - sc) > 2:
            self.runner.msg(f"Reset bị từ chối: xe chưa dừng/lái chưa giữa (drive={t.get('drive')}, servo={t.get('servo')}). "
                            "Bấm STOP và chờ lái về giữa.")
            return
        scn = self.lib[self.monitor.selected_id()]
        self.world = World(scn.scene)
        self.camera.set_world(self.world)
        self.vehicle.reset(self.world.road.lane_center(scn.scene.start_lane) + scn.scene.start_offset_m,
                           steer_bias_deg=scn.scene.steer_bias_deg)
        self.camera.set_vision("normal")
        self.trail.clear()
        self.scene_case, self.scene_ok = scn.id, True
        self.traffic_live = True
        self.runner.state = IDLE if self.runner.state == DONE else self.runner.state
        self.verdict_text = ""
        self.runner.msg(f"Đã reset cảnh cho ca {scn.id} (xe dừng, lái giữa xác nhận). "
                        "Lưu ý: bật lại ADAS không đồng nghĩa khóa STOP đã CLEAR.")

    def start_case(self):
        if self.runner.state == RUNNING:
            return
        scn = self.lib[self.monitor.selected_id()]
        if scn.id != self.scene_case or not self.scene_ok:
            self.runner.msg("Cần Reset cảnh cho đúng ca đã chọn trước khi bắt đầu.")
            return
        if self.vehicle.s.distance > 0.05:
            self.scene_ok = False
            self.runner.msg("Xe ảo đã di chuyển sau lần reset: reset lại cảnh.")
            return
        problems = self.runner.preconditions(scn, self._tele(), self.scene_ok)
        if problems:
            self.runner.msg("Không thể bắt đầu: " + " | ".join(problems))
            return
        txt = (f"Ca {scn.id}: {scn.title}\n\n"
               + ("CHẾ ĐỘ GIẢ: không có phần cứng; mọi thao tác chỉ tác động xe ảo.\n\n" if self.fake else
                  "Bắt đầu ca CHỈ dựng cảnh và ghi log: KHÔNG có lệnh ga/lái nào được gửi tự động.\n"
                  "Người lái tự giữ ga trên app (xe thật phải kê bánh khỏi mặt đất, có người trực STOP).\n\n")
               + "Pi phải đang chạy chương trình nhận diện (gửi ASSIST xuống ESP32).\n"
               + ("\n".join("• " + n for n in scn.operator_notes) + "\n\n" if scn.operator_notes else "")
               + "Bắt đầu?")
        if not self.monitor.ask("Xác nhận bắt đầu", txt):
            return
        self.runner.start(scn, self.world, self.vehicle)     # builds the scenario only; never sends throttle
        self.verdict_text = f"ĐANG CHẠY {scn.id}"
        self.verdict_color = "#1565c0"

    def finish_case(self):
        if self.runner.state == RUNNING:
            self.runner.finish_by_user()
            self._after_run()

    def run_all_hint(self):
        self.runner.msg("Chạy tuần tự: chọn từng ca, Reset cảnh, Bắt đầu. Mỗi ca cần reset khóa STOP (xem README mục 7).")

    def do_stop(self):
        t = clock.now()
        if self.fake:
            self.drive.stop(t, "STOP")
            self._push_control()
            self.runner.msg("STOP (FAKE: chỉ xe ảo)")
        elif self.drive_mode == "laptop" and self.ws is not None and self.ws.connected:
            self.drive.stop(t, "STOP")
            self._push_control()
            self.runner.msg("Đã gửi STOP tới ESP32.")
        else:
            self.runner.msg("Chế độ lái bằng điện thoại / chưa kết nối ESP32: app KHÔNG gửi STOP. "
                            "Bấm STOP trên điện thoại! (USB không được dùng để gửi lệnh.)")
        if self.runner.state == RUNNING:
            self.runner._end(t, invalid="STOP thủ công bởi người điều khiển (ca không tính kết quả).")
            self._after_run()

    def hold(self, down: bool):                      # legacy name used by older tools
        self.throttle(down)

    def toggle_cruise(self):
        """FAKE only: endless drive with traffic, for eyeballing lane / vehicle detection."""
        if not self.fake or self.fake_esp is None:
            self.runner.msg("Chạy liên tục chỉ có ở chế độ giả (--fake).")
            return
        if self.runner.state == RUNNING:
            self.runner.msg("Đang chạy ca: kết thúc ca trước.")
            return
        f = self.fake_esp
        if self.cruise is None:
            self.traffic_live = False
            self.world = World(cruise.build_scene())
            self.camera.set_world(self.world)
            self.vehicle.reset(self.world.road.lane_center(1))
            self.cruise = cruise.Cruise(self.world)
            self.trail.clear()
            f.unlatch()
            f.set_servo(self.cfg["servo"]["center"])
            f.set_drive(1, 100)
            self.scene_ok = False
            self.runner.msg("CRUISE: xe chạy liên tục (PWM 100), đường lặp vô hạn, xe cộ sinh liên tục. "
                            "Chỉnh lái bằng thanh servo; STOP/Cruise để dừng.")
        else:
            self.cruise = None
            f.set_drive(0)
            f.set_servo(self.cfg["servo"]["center"])
            self.runner.msg("CRUISE tắt. Chọn ca và Reset cảnh để chạy ca bình thường.")

    def op_done(self):
        self.runner.mark_op()

    def fake_input(self, what, val):
        f = self.fake_esp
        if f is None:
            return
        if what == "fwd":
            f.set_drive(int(val))
        elif what == "pwm":
            f.speed = int(val)
        elif what == "servo":
            f.set_servo(val)
        elif what == "stop":
            f.do_stop()
        elif what == "unlatch":
            f.unlatch()

    def camera_changed(self, v: dict):
        self.camera.set_camera(pos=[v["x"], v["y"], v["z"]], pitch_deg=v["pitch"], heading_deg=v["heading"],
                               hfov_deg=v["hfov"])

    def export_report(self):
        if not self.runner.results:
            self.runner.msg("Chưa có kết quả để xuất.")
            return
        mp, jp = build_report(self.runner.results, self.cfg, ROOT / self.cfg["run"]["log_dir"])
        self.runner.msg(f"Đã xuất báo cáo: {mp}")

    def quit(self):
        if self._quit:
            return
        self._quit = True
        try:
            if self.runner.state == RUNNING:
                self.runner._end(clock.now(), invalid="Ứng dụng bị đóng giữa ca.")
            self.drive.close(clock.now())              # clears held keys
            if self.ws is not None and self.ws.connected and self.esp_driver is not None:
                self.esp_driver.release_all()          # laptop mode: DRIVE,S / STEER,0 / STOP before the socket closes
                time.sleep(0.15)
        finally:
            if self.ws is not None:
                self.ws.shutdown()
            if self.control_log is not None:
                self.control_log.close()
            if self.mock_server is not None:
                self.mock_server.stop()
            self.source.stop()
            self.camera.destroy()
            try:
                self.root.destroy()
            except Exception:  # noqa: BLE001
                pass

    def _after_run(self):
        r = self.runner.result
        if r:
            self.verdict_text = f"{r['case']}: {r['verdict']} — {r['reason'][:160]}"
            self.verdict_color = {"PASS": "#1b5e20", "FAIL": "#b71c1c"}.get(r["verdict"], "#e65100")
            self.monitor.set_results(self.runner.results)

    # -------------------------------------------------------- main loop
    def tick(self):
        if self._quit:
            return
        try:
            self._tick()
        except Exception as exc:  # noqa: BLE001 - render/loop error must never become a PASS
            import traceback
            traceback.print_exc()
            if self.runner.state == RUNNING:
                self.runner._end(clock.now(), invalid=f"Lỗi dựng hình/vòng lặp: {exc!r}")
                self._after_run()
            self.runner.msg(f"LỖI VÒNG LẶP: {exc!r}")
        if not self._quit:
            self.root.after(4, self.tick)

    def _tick(self):
        now = clock.now()
        dt = min(max(now - self.last, 0.0), 0.1)
        self.last = now
        tele = self._tele()
        frozen = not self._fresh()
        self._drive_tick(now, dt)
        if tele is not None and not self._calib_warned and not tele.fake and "servoCenter" in tele.d:
            sv = self.cfg["servo"]
            esp = (tele.d.get("servoLeft"), tele.d.get("servoCenter"), tele.d.get("servoRight"))
            if esp != (sv["left"], sv["center"], sv["right"]):
                self.runner.msg(f"CẢNH BÁO: hiệu chuẩn servo trên ESP32 {esp} khác config "
                                f"{(sv['left'], sv['center'], sv['right'])}. Lưu 50/90/130 bằng lệnh CAL trên điện thoại.")
            fw = tele.d.get("demoFirmware")
            hi = self.cfg["servo"]["servo_high_turns"]
            if fw == 4 and hi == "left" or (fw is None and hi == "right"):
                self.runner.msg(f"CẢNH BÁO: servo_high_turns='{hi}' không khớp quy ước lái của firmware "
                                f"{'V4 (âm=servoLeft ⇒ cao=phải)' if fw == 4 else 'V2/V3 đảo chiều (cao=trái)'}. Chạy T_LR để xác nhận.")
            self._calib_warned = True
        run_active = self.runner.state == RUNNING
        age_ms = self.source.age_ms()
        stale = (not frozen) and age_ms is not None and age_ms > self.cfg["usb"].get("stale_warn_ms", 250)
        pose0 = (self.vehicle.s.x, self.vehicle.s.y, self.vehicle.s.psi)     # last pose before this step
        if frozen:
            self.vehicle.freeze()
            if not self._frozen_msg and tele is not None:
                self.runner.msg("MẤT TELEMETRY USB: mô phỏng đóng băng (không chạy tiếp bằng trạng thái cuối).")
            self._frozen_msg = True
        else:
            self._frozen_msg = False
            self.vehicle.step(tele, dt)
            if run_active:
                wev = self.world.step(dt, self.vehicle.s.y, now - self.runner.t0)
                if wev:
                    self.runner.world_events(now, wev)
            elif self.traffic_live and self.cruise is None:
                # traffic moves from Reset on; scripted cut-ins are NOT armed until the run starts (ego_y=None)
                self.world.step(dt, None)
            elif self.cruise is not None:
                sv = self.vehicle.s
                shift = self.cruise.step(sv.x, sv.y, sv.v, dt)
                if shift:
                    sv.y -= shift
                    self.trail.clear()
        s = self.vehicle.s
        # keep road end from being driven off during free drive: clamp only visually (no collision logic)
        truth = self.world.truth(now - self.runner.t0 if run_active else 0.0, s.x, s.y, s.psi, s.v,
                                 self.cfg["vehicle"]["length_m"], self.cfg["vehicle"]["width_m"])
        self._truth = truth
        if truth.collision and not self.vehicle.blocked:
            # no tunnelling: back to the last non-overlapping pose, stay stopped until the next scene reset
            self.vehicle.block(pose0)
            self.runner.msg(f"VA CHẠM với {truth.collision}: xe ảo dừng tại chỗ (cần Reset cảnh).")
        if not run_active and s.distance > 0.05 and self.scene_ok:
            self.scene_ok = False       # moved since reset: next run needs a fresh reset
        self.camera.update_ego(s.x, s.y, s.psi)
        self.camera.sync_obstacles()
        if len(self.trail) == 0 or math.hypot(self.trail[-1][0] - s.x, self.trail[-1][1] - s.y) > 1.0:
            self.trail.append((s.x, s.y))
        self.runner.tick(now, tele, truth, s.steer_norm, s.delta, frozen)
        if self.runner.state == DONE and self.runner.result and not self.verdict_text.startswith(self.runner.result["case"]):
            self._after_run()
        if now - self._last_render >= 1.0 / self.cfg["camera"]["fps"] - 0.002:
            self._last_render = now
            self.camera.render_frame()
            if self.camera.closed:
                self.quit()
                return
        if now - self._last_mon >= 0.066:
            self._last_mon = now
            self.monitor.update(self._snapshot(tele, frozen, truth, stale))
        self.root.update_idletasks()
        self.root.update()

    focus_override = None          # tests: True/False forces the focus state

    def _focus_in(self) -> bool:
        if self.focus_override is not None:
            return self.focus_override
        try:
            return self.root.focus_displayof() is not None and self.root.state() != "iconic"
        except tk.TclError:
            return True

    def _drive_tick(self, now: float, dt: float):
        d = self.drive
        # app lost keyboard focus while something is held: clear it and STOP (key-release would never arrive)
        if (d.active or d.held) and not self._focus_in():
            d.focus_lost(now)
            self.runner.msg("Mất tiêu điểm cửa sổ khi đang giữ ga/lái: đã thả ga và gửi STOP.")
            self._push_control()
        if self.ws is not None and not self.fake and self.drive_mode == "laptop":
            w = self.ws
            open_now = w.connected
            if w.epoch != self._ws_epoch:                           # new connection: nothing carried over
                self._ws_epoch = w.epoch
                d.link_up(now)
                self.esp_driver.reset()
                tl = self._tele()
                d.set_assist(bool(tl is not None and tl.get("mode") == "AUTO"))   # show what the ESP32 is really in
                self.runner.msg(f"Đã kết nối ESP32, phiên {w.session}: ga = 0, nhả rồi nhấn ga để chạy.")
            elif self._link_was_open and not open_now:
                d.link_down(now, "Mất kết nối ESP32")
                self.runner.msg("MẤT KẾT NỐI ESP32: đã xóa ga/lái đang giữ (ESP32 tự dừng khi WebSocket ngắt).")
            self._link_was_open = open_now
        d.tick(dt, now)
        self._push_control()

    def _lights(self, tele):
        if tele is None:
            return None
        d = tele.d
        if "ledL" in d and "ledR" in d:
            return {"L": bool(d["ledL"]), "R": bool(d["ledR"]), "exact": True}
        sig = d.get("adasSignal", 0)
        hz = bool(d.get("hazard"))
        return {"L": bool(d.get("left")) or sig < 0 or hz or bool(d.get("rear")),
                "R": bool(d.get("right")) or sig > 0 or hz or bool(d.get("rear")), "exact": False}

    def _ctrl_snapshot(self, tele, frozen) -> dict:
        """Everything the control/status panel shows. Missing feedback stays None => "chưa có dữ liệu"."""
        d = self.drive
        out = d.output()
        w = self.ws
        c = {"fake": self.fake, "mode": "FAKE" if self.fake else self.drive_mode,
             "ws_status": "FAKE (không có kết nối)" if self.fake else
             ("không dùng (lái bằng điện thoại)" if self.drive_mode == "phone" else (w.status if w else "chưa kết nối")),
             "session": w.session if w else None, "seq": w.seq if w else None,
             "req_level": d.level, "held": d.held, "req_throttle": out.throttle, "steer_req": out.steer,
             "assist_on": d.assist, "notice": d.notice, "need_release": d.need_release,
             "esp_age_ms": self.source.age_ms(), "esp_fresh": tele is not None and not frozen,
             "esp_pwm": None if tele is None or frozen else tele.pwm_applied,
             "esp_drive": None if tele is None else tele.get("drive"),
             "esp_servo": None if tele is None else tele.get("servo"),
             "esp_mode": None if tele is None else tele.get("mode"),
             "esp_phase": None if tele is None else tele.get("adasPhase"),
             "esp_stop": None if tele is None else (tele.get("stopReason") if tele.get("demoStopLatched") or not tele.get("drive") else None),
             "last_cmd": w.sent_log[-1][1] if w and w.sent_log else None}
        return c

    def _snapshot(self, tele, frozen, truth, stale=False):
        s = self.vehicle.s
        msgs = self.runner.messages[self._msg_idx:]
        self._msg_idx = len(self.runner.messages)
        if len(self.runner.messages) >= 300:
            self._msg_idx = 0
        run = self.runner.state
        return {
            "fake": self.fake, "tele": tele, "frozen": frozen, "stale": stale, "usb_status": getattr(self.source, "status", "?"),
            "ws_status": self.ws.status if self.ws else ("n/a (FAKE)" if self.fake else "không dùng"), "holding": self.drive.held,
            "mock": self.mock, "ctrl": self._ctrl_snapshot(tele, frozen),
            "age_ms": self.source.age_ms(), "stats": getattr(self.source, "stats", None),
            "ego": {"x": s.x, "y": s.y, "psi": s.psi, "v": s.v, "delta": s.delta, "dist": s.distance},
            "road": self.world.road, "truth": truth, "trail": self.trail,
            "obstacles": [{"corners": o.corners(), "kind": o.kind, "lane": o.lane, "y": o.y} for o in self.world.obstacles],
            "lights": self._lights(tele), "pending_op": self.runner.pending_op,
            "verdict_text": self.verdict_text if run != RUNNING else f"ĐANG CHẠY {self.runner.scn.id}  t={clock.now() - self.runner.t0:5.1f}s",
            "verdict_color": self.verdict_color, "new_messages": msgs,
        }

    def run(self):
        self.root.after(10, self.tick)
        self.root.mainloop()


def build_parser():
    ap = argparse.ArgumentParser(description="ADAS 3D closed-loop tester")
    ap.add_argument("--config")
    ap.add_argument("--port", help="COM port of ESP32 USB (overrides config)")
    ap.add_argument("--ws", help="ESP32 WebSocket for laptop drive mode, default ws://192.168.4.1:81/ (overrides config)")
    ap.add_argument("--drive-mode", choices=["phone", "laptop"], default="phone",
                    help="REAL: phone (default, app only reads USB) or laptop (app drives the ESP32)")
    ap.add_argument("--mock", action="store_true", help="REAL code path with an in-process MOCK ESP32 over localhost (no hardware, SIM_ONLY)")
    ap.add_argument("--fake-scripted", action="store_true", help="FAKE only: let scenario steps drive the fake car (default OFF)")
    ap.add_argument("--fake", action="store_true", help="FAKE telemetry (no hardware). Never gives PASS.")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--offscreen", action="store_true", help="headless camera buffer (tests)")
    ap.add_argument("--front-ahead", type=float, help="D_USER: obstacle distance ahead in m")
    ap.add_argument("--front-speed", type=float, help="D_USER: obstacle speed in m/s (0 = stationary)")
    ap.add_argument("--front-kind", choices=["car", "truck"], default="car", help="D_USER: obstacle kind")
    ap.add_argument("--block", choices=["none", "left", "right", "both"], help="D_USER: block adjacent lane(s)")
    ap.add_argument("--selftest", type=float, default=0, help="run N seconds with fake telemetry then exit (CI)")
    return ap
