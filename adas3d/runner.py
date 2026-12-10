"""Scenario runner: preconditions, timed/conditional laptop steps, recording, safety ends, scoring.

The runner never moves the virtual vehicle and never decides avoidance. It only (1) sends the
operator-style test commands of a scenario through the WebSocket commander (or the fake ESP
in FAKE mode) and (2) records ESP32 telemetry + simulation ground truth for scoring.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from . import clock
from .protocol import Telemetry
from .runlog import RunLog
from .scenario import Scenario
from .metrics import format_table
from .scoring import Record, evaluate
from .world import TruthFrame

IDLE, RUNNING, DONE = "IDLE", "RUNNING", "DONE"


class Runner:
    def __init__(self, cfg: dict, source, ws, fake_esp=None, log_dir: Path | None = None, fake=False, mock=False):
        self.cfg = cfg
        self.source = source            # UsbReader / FakeEsp / MockEsp (latest())
        self.ws = ws                    # WsCommander to the ESP32 in laptop-drive mode (runner only sends STOP); None otherwise
        self.fake_esp = fake_esp
        self.fake_path = fake           # FAKE: actions act on the virtual car only
        self.fake = fake or mock        # results are SIM_ONLY (never PASS) for FAKE and for the mock Pi/ESP rig
        self.scripted_cmds = bool(cfg.get("fake", {}).get("scripted_cmds", False))   # FAKE only, default OFF
        self.log_dir = Path(log_dir or Path(cfg["run"]["log_dir"]))
        self.state = IDLE
        self.scn: Scenario | None = None
        self.result: dict | None = None
        self.messages: list[str] = []
        self.pending_op: tuple[str, str] | None = None
        self._lock = threading.Lock()
        self._ext_events: list[dict] = []
        self.results: list[dict] = []
        self.vision_cb = None            # set by the app: callable(mode) -> None (camera freeze / black / normal)
        self._stale_on = False

    # ------------------------------------------------------------ messages
    def msg(self, text: str):
        self.messages.append(f"{clock.now():10.3f}  {text}")
        self.messages = self.messages[-300:]

    # ------------------------------------------------------------ preconditions
    def preconditions(self, scn: Scenario, tele: Telemetry | None, scene_reset_ok: bool) -> list[str]:
        p: list[str] = []
        loss = self.cfg["usb"]["loss_timeout_ms"] / 1000.0
        if tele is None or clock.now() - tele.t_rx > loss:
            p.append("Không có telemetry USB mới.")
            return p
        sc = self.cfg["servo"]["center"]
        if tele.get("drive") != 0:
            p.append("Xe đang chạy (drive != 0): bấm STOP trên điện thoại/giám sát trước.")
        if abs(tele.get("servo", sc) - sc) > 2:
            p.append(f"Lái chưa về giữa (servo={tele.get('servo')}).")
        if not scene_reset_ok:
            p.append("Cần Reset cảnh (khi xe đã dừng và lái giữa).")
        if not self.fake:
            # Scenario steps NEVER drive the real car: nothing to require from the control link here.
            if scn.needs_ext_firmware and not tele.has_ext:
                p.append("Firmware chưa có bản vá telemetry USB (usbProto): nhiều tiêu chí sẽ INCONCLUSIVE.")
        return p

    # ------------------------------------------------------------ run control
    def start(self, scn: Scenario, world, vehicle):
        self.scn, self.world, self.vehicle = scn, world, vehicle
        self.t0 = clock.now()
        self._blocked_msg = False
        self.state = RUNNING
        self.result = None
        self.pending_op = None
        self._fired: set[int] = set()
        self._when_armed: dict[int, float] = {}
        self._retry: dict = {}
        self._tele_rec: list = []
        self._truth_rec: list = []
        self._events: list = []
        self._ext_events = []
        self._last_tele_n = -1
        self._moved = False
        self._stopped_since: float | None = None
        self.invalid: str | None = None
        self._boot = None
        self._stale_on = False
        meta = {"case": scn.id, "title": scn.title, "scene": scn.scene.to_dict(), "seed": scn.scene.seed,
                "fake": self.fake, "config": {k: v for k, v in self.cfg.items() if not k.startswith("_")},
                "target_lane_policy": scn.target_lane, "mode": scn.mode, "adas": scn.adas,
                "steps": scn.steps, "checks": scn.checks, "started_wall": clock.now()}
        self.log = RunLog(self.log_dir, scn.id, meta)
        self.msg(f"BẮT ĐẦU ca {scn.id} (fake={self.fake}) → {self.log.dir}")
        if self.ws is not None:
            self.ws.on_event = self._on_ws_event

    def _on_ws_event(self, e: dict):
        with self._lock:
            self._ext_events.append(e)

    def _rel(self, t_abs: float) -> float:
        return t_abs - self.t0

    def mark_op(self):
        if self.pending_op:
            text, mark = self.pending_op
            ev = {"t": self._rel(clock.now()), "ev": "op", "mark": mark, "text": text}
            self._events.append(ev)
            self.log.event(ev)
            self.msg(f"Người điều khiển xác nhận: {mark}")
            self.pending_op = None

    def operator_note(self, text: str):
        ev = {"t": self._rel(clock.now()), "ev": "op", "mark": "note", "text": text}
        self._events.append(ev)
        self.log.event(ev)

    # ------------------------------------------------------------ per-tick
    def tick(self, now: float, tele: Telemetry | None, truth: TruthFrame, steer_norm: float, delta: float,
             frozen: bool):
        if self.state != RUNNING:
            return
        rel = self._rel(now)
        # drain ws events (cmd timestamps, connection loss)
        with self._lock:
            ext, self._ext_events = self._ext_events, []
        for e in ext:
            ev = dict(e)
            ev["t"] = self._rel(e["t"])
            self._events.append(ev)
            self.log.event(ev)
            if e["ev"] in ("ws_error",) or (e["ev"] == "ws_closed" and not self._intentional_drop()):
                self._end(now, invalid="Mất kết nối WebSocket tới ESP32 giữa ca (lỗi giao tiếp).")
                return

        loss = self.cfg["usb"]["loss_timeout_ms"] / 1000.0
        warn = self.cfg["usb"].get("stale_warn_ms", 250) / 1000.0
        age = None if tele is None else now - tele.t_rx
        if age is not None and age > warn and age <= loss and not self._stale_on:
            self._stale_on = True
            ev = {"t": rel, "ev": "stale", "age_ms": round(age * 1000.0)}
            self._events.append(ev)
            self.log.event(ev)
            self.msg(f"CẢNH BÁO: dữ liệu ESP32 cũ {age * 1000:.0f} ms (> {warn * 1000:.0f} ms); sẽ dừng ca nếu > {loss * 1000:.0f} ms.")
        elif age is not None and age <= warn:
            self._stale_on = False
        if tele is None or age > loss:
            self._end(now, invalid=f"Mất telemetry USB > {loss * 1000:.0f} ms: mô phỏng đóng băng, ca không hợp lệ.")
            return
        if tele.n != self._last_tele_n:
            self._last_tele_n = tele.n
            self._tele_rec.append((self._rel(tele.t_rx), tele.d))
            self.log.telemetry(self._rel(tele.t_rx), tele.t_rx, tele.d, tele.fake)
            b = tele.get("boot")
            if b is not None:
                if self._boot is not None and b != self._boot:
                    self._end(now, invalid="ESP32 reset giữa ca (boot id đổi).")
                    return
                self._boot = b
            if tele.drive_input != 0:
                self._moved = True

        fr = {"t": rel, "ego_x": truth.ego_x, "ego_y": truth.ego_y, "ego_psi": truth.ego_psi, "ego_v": truth.ego_v,
              "lane": truth.lane, "lane_offset": truth.lane_offset, "front_gap": truth.front_gap,
              "front_id": truth.front_id, "collision": truth.collision, "out_of_road": truth.out_of_road,
              "heading_err": truth.heading_err, "min_dist": truth.min_dist}
        self._truth_rec.append(fr)
        self.log.truth(fr, steer_norm, delta * 57.29578, frozen)

        self._run_steps(now, rel, tele)

        if truth.collision:
            ev = {"t": rel, "ev": "COLLISION", "id": truth.collision, "ego_v": round(truth.ego_v, 3),
                  "ego_y": round(truth.ego_y, 3)}
            self._events.append(ev)
            self.log.event(ev)
            self._end(now, reason=f"va chạm với {truth.collision}")
            return
        if truth.out_of_road:
            self._end(now, reason="xe ảo ra ngoài vùng đường")
            return
        if tele.drive_input == 0 and self._moved:
            self._stopped_since = self._stopped_since or now
            if self.scn.auto_end_stopped_s and now - self._stopped_since >= self.scn.auto_end_stopped_s:
                self._end(now, reason="xe đã dừng ổn định")
                return
        else:
            self._stopped_since = None
        if rel >= self.scn.duration_s:
            self._end(now, reason="hết thời gian ca")

    def world_events(self, now: float, events: list[dict]):
        """Ground-truth scene events (e.g. a scripted cut-in). Recorded for scoring only."""
        if self.state != RUNNING:
            return
        for e in events:
            ev = {"t": self._rel(now), "ev": "world", **e}
            self._events.append(ev)
            self.log.event(ev)
            self.msg(f"Cảnh: {e['name']} ({e.get('id')})")

    def _intentional_drop(self) -> bool:
        return any(s.get("ws_drop") and i in self._fired for i, s in enumerate(self.scn.steps))

    def _run_steps(self, now, rel, tele):
        for i, s in enumerate(self.scn.steps):
            if i in self._fired:
                continue
            fire = False
            if "at" in s and rel >= s["at"]:
                fire = True
            elif "when" in s:
                ph = s["when"].get("phase")
                if i not in self._when_armed and tele.get("adasPhase") in (ph or []):
                    self._when_armed[i] = rel
                if i in self._when_armed and rel - self._when_armed[i] >= s.get("delay", 0.0):
                    fire = True
            if not fire:
                continue
            if s.get("retry_s") and "until_mode" in s:
                st = self._retry.setdefault(i, {"first": rel, "last": -9.0})
                if tele.get("mode") == s["until_mode"] or rel - st["first"] > s["retry_s"]:
                    self._fired.add(i)
                    if tele.get("mode") != s["until_mode"]:
                        self.msg(f"{s['cmds'][0]} không được ESP32 chấp nhận trong {s['retry_s']}s (Pi có đang gửi CLEAR?)")
                    continue
                if rel - st["last"] >= 0.5:
                    st["last"] = rel
                    if st["first"] == rel:
                        self._execute(s, rel, now)
                    else:
                        for cmd in s.get("cmds", []):
                            self._send(cmd, rel)
                continue
            self._fired.add(i)
            self._execute(s, rel, now)

    def _execute(self, s: dict, rel: float, now: float):
        if s.get("name"):
            ev = {"t": rel, "ev": "step", "name": s["name"]}
            self._events.append(ev)
            self.log.event(ev)
        if s.get("op"):
            self.pending_op = (s["op"], s.get("mark", "op"))
            self.msg("THAO TÁC NGƯỜI: " + s["op"])
        for cmd in s.get("cmds", []):
            self._send(cmd, rel)
        if s.get("vision"):
            ev = {"t": rel, "ev": "vision", "mode": s["vision"]}
            self._events.append(ev)
            self.log.event(ev)
            self.msg(f"Mất hình ảnh mô phỏng: {s['vision']}" if s["vision"] != "normal" else "Hình ảnh camera khôi phục")
            if self.vision_cb is not None:
                self.vision_cb(s["vision"])
        if (s.get("pause_keep") or s.get("ws_drop")) and self.fake_path and self.scripted_cmds and self.fake_esp:
            self.msg("Mô phỏng ngừng KEEP/đóng WebSocket (FAKE)")
            self.fake_esp.set_drive(0)
        elif s.get("pause_keep") or s.get("ws_drop"):
            self.msg("Bỏ qua bước ngắt KEEP/WebSocket của ca (chỉ FAKE có kịch bản tự động).")

    def _send(self, cmd: str, rel: float):
        """Scenario command. REAL/mock: NEVER sent (the driver alone commands the car through the Pi).
        FAKE: applied to the fake car only when `scripted_cmds` is on (default off)."""
        if self.fake_path and self.scripted_cmds:
            ev = {"t": rel, "ev": "cmd", "cmd": cmd, "fake": True}
            self._events.append(ev)
            self.log.event(ev)
            self._fake_apply(cmd)
            return
        ev = {"t": rel, "ev": "cmd_blocked", "cmd": cmd}
        self._events.append(ev)
        self.log.event(ev)
        if not getattr(self, "_blocked_msg", False):
            self._blocked_msg = True
            self.msg("Lệnh tự động của ca bị chặn (" + cmd + "...): chỉ người lái điều khiển ga/lái"
                     + ("; FAKE: bật [fake] scripted_cmds hoặc --fake-scripted nếu cần kịch bản" if self.fake_path else "") + ".")

    def _fake_apply(self, cmd: str):
        f = self.fake_esp
        if f is None:
            return
        n = cmd.split(",")
        if n[0] == "DRIVE":
            f.set_drive(1 if n[1] == "F" else (-1 if n[1] == "R" else 0))
        elif n[0] == "SPEED":
            f.speed = int(n[1])
        elif n[0] == "STEER":
            w = max(-90, min(90, int(n[1])))
            f.set_servo(f.servo_c - w * (f.servo_c - f.servo_l) / 90.0)
        elif n[0] == "STOP":
            f.do_stop()

    # ------------------------------------------------------------ end & scoring
    def finish_by_user(self):
        if self.state == RUNNING:
            self._end(clock.now(), reason="kết thúc bởi người điều khiển")

    def _end(self, now: float, reason: str | None = None, invalid: str | None = None):
        if self.state != RUNNING:
            return
        # safety: leave the car stopped through the valid control path
        if invalid:
            self.msg("LỖI AN TOÀN: " + invalid)
        if self.ws is not None and self.ws.connected and not self.fake_path:
            try:
                self.ws.send("STOP")
                self.msg("Đã gửi STOP tới ESP32 khi kết thúc ca.")
            except Exception:  # noqa: BLE001
                pass
        elif invalid and not self.fake_path:
            self.msg("App không có đường điều khiển (lái bằng điện thoại hoặc mất kết nối): hãy bấm STOP trên điện thoại và kiểm tra xe.")
        if self.fake and self.fake_esp:
            self.fake_esp.do_stop()
        if self.vision_cb is not None:
            self.vision_cb("normal")
        rel = self._rel(now)
        rec = Record(tele=self._tele_rec, truth=self._truth_rec, events=self._events, fake=self.fake,
                     invalid_reason=invalid, duration=rel, cfg=self.cfg, original_lane=self.scn.scene.start_lane)
        res = evaluate(self.scn.id, self.scn.checks, rec)
        res.update({"end_reason": reason or invalid, "duration_s": round(rel, 3), "fake": self.fake,
                    "log_dir": str(self.log.dir), "seed": self.scn.scene.seed, "telemetry_frames": len(self._tele_rec),
                    "steer_direction_verified": self.cfg["servo"].get("steer_direction_verified", False)})
        self.result = res
        self.results.append(res)
        self.log.event({"t": rel, "ev": "end", "reason": reason or invalid})
        self.log.write_json("latency.json", res.get("metrics", {}).get("latency_marks", {}))
        self.log.finish(res)
        self.state = DONE
        self.msg(f"KẾT THÚC ca {self.scn.id}: {res['verdict']} ({reason or invalid})")
        for k, v in format_table(res.get("metrics", {})) if "error" not in res.get("metrics", {}) else []:
            self.msg(f"   {k}: {v}")
        if self.ws is not None:
            self.ws.on_event = lambda e: None
