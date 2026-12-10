"""Monitor window (Tkinter): top-down view, ESP32 state, connections, controls, results.

Separate from the camera window. It is placed so that it does not cover the camera window
(layout auto/right/below/manual). It never draws on the camera window.
"""
from __future__ import annotations

import json
import math
import tkinter as tk
from tkinter import messagebox, ttk

from .world import obb_corners

PX_PER_M = 7.0
EGO_FRAC = 0.22


def compute_geometry(root: tk.Tk, cfg: dict) -> tuple[str, str | None]:
    """Return (geometry, warning) placing the monitor beside/below the camera window."""
    m = cfg["monitor"]
    if m["layout"] == "manual":
        return m["geometry"], None
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    cw, ch = cfg["camera"]["size"]
    ox, oy = cfg["camera"]["origin"]
    fs = cfg["camera"].get("fullscreen")
    if fs:
        return "700x900+40+40", ("Camera toàn màn hình: nếu chỉ có MỘT màn hình, cửa sổ giám sát sẽ che/bị che. "
                                 "Dùng 2 màn hình hoặc tắt fullscreen.")
    right_w = sw - (ox + cw + 16)
    below_h = sh - (oy + ch + 48)
    if m["layout"] in ("auto", "right") and right_w >= 560:
        return f"{right_w}x{sh - 80}+{ox + cw + 16}+0", None
    if m["layout"] in ("auto", "below") and below_h >= 420:
        return f"{min(sw, 1000)}x{below_h - 40}+0+{oy + ch + 48}", None
    return "640x560+0+0", ("Màn hình quá nhỏ để đặt giám sát cạnh cửa sổ camera mà không che. "
                           "Giảm camera.size hoặc dùng màn hình thứ hai (monitor.layout=manual).")


class Monitor:
    def __init__(self, root: tk.Tk, app, cfg: dict, scenarios: dict):
        self.root, self.app, self.cfg, self.scn = root, app, cfg, scenarios
        root.title("ADAS 3D - Giám sát")
        geom, warn = compute_geometry(root, cfg)
        root.geometry(geom)
        root.protocol("WM_DELETE_WINDOW", app.quit)
        self.vars: dict[str, tk.StringVar] = {}
        self.warn_layout = warn
        self._build()
        if warn:
            self.log(warn)

    # ------------------------------------------------------------ layout
    def _build(self):
        r = self.root
        self.banner = tk.Label(r, text="", font=("Segoe UI", 11, "bold"), pady=3)
        self.banner.pack(fill="x")
        self.sub = tk.Label(r, text="", font=("Segoe UI", 9), fg="#a00", wraplength=620, justify="left")
        self.sub.pack(fill="x")

        self.canvas = tk.Canvas(r, width=640, height=190, bg="#2b2f33", highlightthickness=0)
        self.canvas.pack(fill="x", padx=4, pady=2)
        self.mini = tk.Canvas(r, width=640, height=46, bg="#222", highlightthickness=0)
        self.mini.pack(fill="x", padx=4)
        self._drive_panel()

        nb = ttk.Notebook(r)
        self.nb = nb
        nb.pack(fill="both", expand=True, padx=4, pady=4)
        self.tab_run, self.tab_esp, self.tab_cam, self.tab_res = (ttk.Frame(nb) for _ in range(4))
        nb.add(self.tab_run, text="Ca thử")
        nb.add(self.tab_esp, text="ESP32 / Mô phỏng")
        nb.add(self.tab_cam, text="Camera / Fake")
        nb.add(self.tab_res, text="Kết quả")
        self._tab_run()
        self._tab_esp()
        self._tab_cam()
        self._tab_res()

        self.stopbtn = tk.Button(r, text="STOP  (Space / Esc)", bg="#c62828", fg="white",
                                 font=("Segoe UI", 12, "bold"), command=self.app.do_stop)
        self.stopbtn.pack(fill="x", padx=4, pady=3)
        self.stopbtn_hint = tk.Label(r, text="Lái bằng điện thoại: app KHÔNG gửi lệnh nào — dùng nút STOP trên điện thoại.",
                                     fg="#555", font=("Segoe UI", 9, "bold"))
        self.logbox = tk.Text(r, height=6, font=("Consolas", 8), bg="#111", fg="#cfd8dc", state="disabled")
        self.logbox.pack(fill="x", padx=4, pady=(0, 4))

    def _tab_run(self):
        f = self.tab_run
        top = ttk.Frame(f)
        top.pack(fill="x", pady=2)
        self.btn_usb = ttk.Button(top, text="Kết nối USB", command=self.app.toggle_usb)
        self.btn_usb.pack(side="left", padx=2)
        self.btn_ws = ttk.Button(top, text="Kết nối ESP32", command=self.app.toggle_ws)
        self.ids = sorted(self.scn)
        self.cmb = ttk.Combobox(f, values=[f"{k} — {self.scn[k].title}" for k in self.ids], state="readonly")
        self.cmb.current(0)
        self.cmb.pack(fill="x", pady=2)
        self.cmb.bind("<<ComboboxSelected>>", lambda e: (self._sel(), self.root.focus_set()))
        self.desc = tk.Label(f, text="", wraplength=600, justify="left", font=("Segoe UI", 9))
        self.desc.pack(fill="x")
        b = ttk.Frame(f)
        b.pack(fill="x", pady=2)
        ttk.Button(b, text="Reset cảnh", command=self.app.reset_scene).pack(side="left", padx=2)
        ttk.Button(b, text="Bắt đầu", command=self.app.start_case).pack(side="left", padx=2)
        ttk.Button(b, text="Kết thúc", command=self.app.finish_case).pack(side="left", padx=2)
        ttk.Button(b, text="Chạy hết (tuần tự)", command=self.app.run_all_hint).pack(side="left", padx=2)
        ttk.Label(f, text="Reset / Chọn ca / Bắt đầu chỉ dựng cảnh và ghi log; KHÔNG bao giờ tự gửi ga. "
                          "Người lái tự giữ ga ở bảng LÁI XE.", wraplength=600, foreground="#555").pack(fill="x")
        self.opl = tk.Label(f, text="", fg="#b71c1c", font=("Segoe UI", 10, "bold"), wraplength=600, justify="left")
        self.opl.pack(fill="x")
        self.opb = ttk.Button(f, text="Đã thực hiện (đánh dấu mốc)", command=self.app.op_done)
        self.verdict = tk.Label(f, text="", font=("Segoe UI", 12, "bold"), wraplength=600, justify="left")
        self.verdict.pack(fill="x")
        self._sel()

    def _drive_panel(self):
        r = self.root
        self.mode_var = tk.StringVar(value="phone")
        self.mode_frame = tk.LabelFrame(r, text="REAL: cách lái", font=("Segoe UI", 8, "bold"))
        tk.Radiobutton(self.mode_frame, text="Lái bằng điện thoại (app chỉ đọc USB, KHÔNG gửi lệnh)", value="phone",
                       variable=self.mode_var, command=lambda: self.app.set_drive_mode("phone")).pack(anchor="w")
        row0 = tk.Frame(self.mode_frame)
        row0.pack(fill="x")
        tk.Radiobutton(row0, text="Lái bằng laptop (gửi thẳng tới ESP32)", value="laptop", variable=self.mode_var,
                       command=lambda: self.app.set_drive_mode("laptop")).pack(side="left")
        self.btn_ws_holder = row0
        fr = tk.LabelFrame(r, text="LÁI XE (laptop → WebSocket ESP32)   Phím: W/↑ ga, A/← trái, D/→ phải, Space/Esc STOP",
                           font=("Segoe UI", 8, "bold"))
        self.drive_frame = fr
        row = tk.Frame(fr)
        row.pack(fill="x")
        self.btn_left = tk.Button(row, text="◀", width=4, font=("Segoe UI", 14, "bold"))
        self.btn_left.pack(side="left", padx=2, pady=2)
        self.btn_thr = tk.Button(row, text="GIỮ GA (nhấn giữ)", bg="#2e7d32", fg="white", font=("Segoe UI", 12, "bold"))
        self.btn_thr.pack(side="left", fill="x", expand=True, padx=2, pady=2)
        self.btn_right = tk.Button(row, text="▶", width=4, font=("Segoe UI", 14, "bold"))
        self.btn_right.pack(side="left", padx=2, pady=2)
        self.btn_thr.bind("<ButtonPress-1>", lambda e: self.app.throttle(True, "mouse"))
        self.btn_thr.bind("<ButtonRelease-1>", lambda e: self.app.throttle(False))
        self.btn_left.bind("<ButtonPress-1>", lambda e: self.app.steer(-1, True))
        self.btn_left.bind("<ButtonRelease-1>", lambda e: self.app.steer(-1, False))
        self.btn_right.bind("<ButtonPress-1>", lambda e: self.app.steer(+1, True))
        self.btn_right.bind("<ButtonRelease-1>", lambda e: self.app.steer(+1, False))
        row2 = tk.Frame(fr)
        row2.pack(fill="x")
        self.level = tk.Scale(row2, from_=self.cfg["control"]["level_min"], to=self.cfg["control"]["level_max"],
                              orient="horizontal", label="Mức ga (SPEED %)", length=250,
                              command=lambda v: self.app.set_level(float(v)))
        self.level.set(self.cfg["control"]["level_default"])
        self.level.pack(side="left", padx=2)
        self.assist_var = tk.BooleanVar(value=False)
        self.chk_assist = tk.Checkbutton(row2, text="Hỗ trợ bám làn", variable=self.assist_var, font=("Segoe UI", 10, "bold"),
                                         command=lambda: self.app.set_assist(self.assist_var.get()))
        self.chk_assist.pack(side="left", padx=10)
        self.steer_bar = tk.Canvas(row2, width=150, height=18, bg="#222", highlightthickness=0)
        self.steer_bar.pack(side="left", padx=4)
        self.notice = tk.Label(fr, text="", fg="#b71c1c", font=("Segoe UI", 9, "bold"), anchor="w")
        self.notice.pack(fill="x")
        st = tk.LabelFrame(r, text="Trạng thái điều khiển", font=("Segoe UI", 8, "bold"))
        self.status_frame = st
        self._kv(st, [("c_link", "Kết nối laptop–ESP32"), ("c_esp", "Telemetry ESP32 (USB)"),
                      ("c_req", "Ga người lái yêu cầu"), ("c_motor", "Lệnh cuối app đã gửi"),
                      ("c_pwm", "PWM ESP đã áp dụng"), ("c_steer", "Chế độ lái ESP32"),
                      ("c_limit", "Giảm ga / dừng"), ("c_diag", "CLEAR/WAIT (chỉ chẩn đoán)")], cols=2)
        self.c_reason = tk.Label(st, text="", wraplength=620, justify="left", font=("Segoe UI", 8), fg="#333", anchor="w")
        self.c_reason.pack(fill="x")
        self._drive_shown = None

    def show_drive_panel(self, laptop: bool, fake: bool = False):
        """FAKE: panel always (virtual car only). REAL: mode selector always; drive panel/STOP only in laptop mode."""
        for w in (self.mode_frame, self.drive_frame, self.status_frame, self.stopbtn, self.stopbtn_hint):
            w.pack_forget()
        self.btn_ws.pack_forget()
        if fake:
            self.drive_frame.config(text="LÁI XE ẢO (FAKE: chỉ tác động xe ảo)   Phím: W/↑ ga, A/← trái, D/→ phải, Space/Esc STOP")
        else:
            self.mode_frame.pack(fill="x", padx=4, pady=2, before=self.nb)
        if fake or laptop:
            self.drive_frame.pack(fill="x", padx=4, pady=2, before=self.nb)
        self.status_frame.pack(fill="x", padx=4, pady=2, before=self.nb)
        if laptop:
            self.btn_ws.pack(side="left", padx=2)
        if fake or laptop:
            self.stopbtn.pack(fill="x", padx=4, pady=3, before=self.logbox)
        else:
            self.stopbtn_hint.pack(fill="x", padx=4, pady=3, before=self.logbox)

    def _kv(self, parent, keys, cols=2):
        fr = ttk.Frame(parent)
        fr.pack(fill="x", pady=2)
        for i, (k, label) in enumerate(keys):
            self.vars[k] = tk.StringVar(value="-")
            ttk.Label(fr, text=label, font=("Segoe UI", 8)).grid(row=i // cols, column=(i % cols) * 2, sticky="w", padx=2)
            ttk.Label(fr, textvariable=self.vars[k], font=("Consolas", 9, "bold")).grid(row=i // cols, column=(i % cols) * 2 + 1, sticky="w", padx=(0, 10))

    def _tab_esp(self):
        f = self.tab_esp
        self._kv(f, [("usb", "USB"), ("ws", "WebSocket"), ("age", "Tuổi gói USB"), ("rate", "Gói/gap/loại"),
                     ("mode", "mode"), ("drive", "drive"), ("speed", "speed(PWM)"), ("pwm", "PWM áp dụng"),
                     ("servo", "servo/target"), ("wheel", "wheel"), ("phase", "pha ADAS"), ("signal", "xi nhan ADAS"),
                     ("demo", "demo/latched"), ("pi", "piOnline/piAge"), ("assist", "assistAge/Count"),
                     ("stopr", "stopReason"), ("fw", "fw / usbProto"), ("boot", "boot / seq")])
        self.led = tk.Canvas(f, width=240, height=34, bg="#222", highlightthickness=0)
        self.led.pack(anchor="w", pady=2)
        ttk.Label(f, text="Mô phỏng (xe ảo)", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self._kv(f, [("v", "v (m/s ảo)"), ("delta", "bánh lái (°)"), ("lane", "làn / lệch tâm"), ("gap", "gap trước (thật cảnh)"),
                     ("dist", "quãng đường"), ("col", "va chạm / ngoài đường")])

    def _tab_cam(self):
        f = self.tab_cam
        ttk.Label(f, text="Camera hành trình (áp dụng ngay)", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        c = self.cfg["camera"]
        self.camvars = {}
        fr = ttk.Frame(f)
        fr.pack(fill="x")
        items = [("x", c["pos"][0], -2, 2, 0.05), ("y", c["pos"][1], -2, 4, 0.05), ("z", c["pos"][2], 0.3, 3, 0.05),
                 ("pitch", c["pitch_deg"], -30, 30, 0.5), ("heading", c["heading_deg"], -30, 30, 0.5),
                 ("hfov", c["hfov_deg"], 30, 120, 1.0)]
        for i, (n, v, lo, hi, inc) in enumerate(items):
            self.camvars[n] = tk.DoubleVar(value=v)
            ttk.Label(fr, text=n).grid(row=i // 3, column=(i % 3) * 2)
            sb = tk.Spinbox(fr, from_=lo, to=hi, increment=inc, width=6, textvariable=self.camvars[n],
                            command=self._cam_changed)
            sb.grid(row=i // 3, column=(i % 3) * 2 + 1)
            sb.bind("<Return>", lambda e: self._cam_changed())
        ttk.Button(f, text="Sao chép TOML [camera]", command=self._copy_cam).pack(anchor="w", pady=2)
        ttk.Label(f, text="F11 trên cửa sổ camera: bật/tắt toàn màn hình (chỉ dùng khi có màn hình thứ hai).",
                  wraplength=600).pack(anchor="w")
        self.fake_frame = ttk.LabelFrame(f, text="ESP32 GIẢ (chỉ khi chạy --fake)")
        self.fake_frame.pack(fill="x", pady=6)
        fb = ttk.Frame(self.fake_frame)
        fb.pack(fill="x")
        ttk.Button(fb, text="Fwd ON", command=lambda: self.app.fake_input("fwd", 1)).pack(side="left")
        ttk.Button(fb, text="Fwd OFF", command=lambda: self.app.fake_input("fwd", 0)).pack(side="left")
        for p in (100, 93, 80):
            ttk.Button(fb, text=f"PWM {p}", command=lambda p=p: self.app.fake_input("pwm", p)).pack(side="left")
        ttk.Button(fb, text="STOP", command=lambda: self.app.fake_input("stop", 0)).pack(side="left")
        ttk.Button(fb, text="Mở khóa", command=lambda: self.app.fake_input("unlatch", 0)).pack(side="left")
        ttk.Button(fb, text="CRUISE (chạy liên tục + xe cộ)", command=self.app.toggle_cruise).pack(side="left", padx=6)
        self.fservo = tk.Scale(self.fake_frame, from_=self.cfg["servo"]["left"], to=self.cfg["servo"]["right"],
                               orient="horizontal", label="servo mục tiêu (fake)", command=lambda v: self.app.fake_input("servo", float(v)))
        self.fservo.set(self.cfg["servo"]["center"])
        self.fservo.pack(fill="x")

    def _tab_res(self):
        f = self.tab_res
        cols = ("case", "verdict", "lat", "reason")
        self.tree = ttk.Treeview(f, columns=cols, show="headings", height=9)
        for c, w in zip(cols, (60, 110, 90, 360)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="both", expand=True)
        ttk.Button(f, text="Xuất báo cáo (logs/report_*.md/json)", command=self.app.export_report).pack(anchor="w", pady=2)

    # ------------------------------------------------------------ events
    def _sel(self):
        i = self.cmb.current()
        s = self.scn[self.ids[i]]
        notes = ("\n" + "\n".join("• " + n for n in s.operator_notes)) if s.operator_notes else ""
        self.desc.config(text=f"{s.description}\nChế độ: {s.mode} | ADAS: {'bật' if s.adas else 'tắt'} | "
                              f"Làn mục tiêu: {s.target_lane} | Thời lượng tối đa {s.duration_s:.0f}s{notes}")
        self.app.selected = s.id

    def selected_id(self) -> str:
        return self.ids[self.cmb.current()]

    def _cam_changed(self):
        try:
            v = {k: float(x.get()) for k, x in self.camvars.items()}
        except (tk.TclError, ValueError):
            return
        self.app.camera_changed(v)

    def _copy_cam(self):
        v = {k: float(x.get()) for k, x in self.camvars.items()}
        txt = (f"[camera]\npos = [{v['x']}, {v['y']}, {v['z']}]\npitch_deg = {v['pitch']}\n"
               f"heading_deg = {v['heading']}\nhfov_deg = {v['hfov']}\n")
        self.root.clipboard_clear()
        self.root.clipboard_append(txt)
        self.log("Đã sao chép cấu hình camera vào clipboard.")

    def log(self, text: str):
        self.logbox.config(state="normal")
        self.logbox.insert("end", text + "\n")
        self.logbox.see("end")
        self.logbox.config(state="disabled")

    def ask(self, title: str, text: str) -> bool:
        return messagebox.askokcancel(title, text, parent=self.root)

    def ask_choice(self, title, text, a, b):
        return messagebox.askquestion(title, f"{text}\n\nYes = {a}\nNo = {b}", parent=self.root) == "yes"

    # ------------------------------------------------------------ drawing
    def _w2s(self, x, y, ego_y, cy):
        return (self.canvas.winfo_width() * EGO_FRAC + (y - ego_y) * PX_PER_M, cy + x * PX_PER_M)

    def _poly(self, pts, ego_y, cy, **kw):
        flat = []
        for x, y in pts:
            sx, sy = self._w2s(x, y, ego_y, cy)
            flat += [sx, sy]
        self.canvas.create_polygon(*flat, **kw)

    def draw(self, s: dict):
        cv = self.canvas
        cv.delete("all")
        W = max(cv.winfo_width(), 100)
        H = max(cv.winfo_height(), 100)
        road = s["road"]
        hw = road.half_width
        ego = s["ego"]
        ey = ego["y"]
        cy = H / 2 - road.center_x(ey) * PX_PER_M       # keep the road under the ego on a bend
        # road (follows the centre line; straight roads give straight lines)
        y_a, y_b = ey - EGO_FRAC * W / PX_PER_M - 2, ey + (1 - EGO_FRAC) * W / PX_PER_M + 2
        ys = [y_a + k * 3.0 for k in range(int((y_b - y_a) / 3.0) + 2)]

        def edge(w):
            return [c for y in ys for c in self._w2s(road.center_x(y) + w / road.cos_theta(y), y, ey, cy)]
        left, right = edge(-hw), edge(hw)
        rpts = left + [v for i in range(len(right) - 2, -1, -2) for v in (right[i], right[i + 1])]
        cv.create_polygon(*rpts, fill="#4a4d52", outline="")
        cv.create_line(*left, fill="#eee", width=2)
        cv.create_line(*right, fill="#eee", width=2)
        for i in range(1, road.lanes):
            cv.create_line(*edge(-hw + i * road.lane_width), fill="#bbb", dash=(8, 14))
        for lane in range(road.lanes):
            cv.create_text(8, cy + road.lane_lateral(lane) * PX_PER_M, text=str(lane),
                           fill="#9aa", anchor="w", font=("Segoe UI", 7))
        for o in s["obstacles"]:
            self._poly(o["corners"], ey, cy, fill="#c0392b" if o["kind"] == "car" else "#d68910", outline="#fff")
        pts = obb_corners(ego["x"], ego["y"], ego["psi"], 4.5, 1.8)
        self._poly(pts, ey, cy, fill="#27ae60", outline="#fff", width=2)
        # tail lamps from ESP32 instantaneous outputs (rear = back edge = pts[0], pts[1])
        L = s.get("lights")
        for idx, on in ((0, L and L["L"]), (1, L and L["R"])):
            sx, sy = self._w2s(*pts[idx], ey, cy)
            cv.create_oval(sx - 4, sy - 4, sx + 4, sy + 4, fill="#ff3b30" if on else "#4b1d1b", outline="")
        if s.get("frozen"):
            cv.create_text(W / 2, 14, text="MẤT TÍN HIỆU — MÔ PHỎNG ĐÓNG BĂNG", fill="#ff5252", font=("Segoe UI", 11, "bold"))
        # mini-map
        mc = self.mini
        mc.delete("all")
        mw = max(mc.winfo_width(), 100)
        L_total = road.length
        mc.create_rectangle(0, 12, mw, 34, fill="#3b3f44", outline="")
        for o in s["obstacles"]:
            xx = max(0, min(mw, o["y"] / L_total * mw))
            mc.create_rectangle(xx - 3, 14 + (o["lane"]) * 6, xx + 3, 20 + o["lane"] * 6, fill="#c0392b", outline="")
        for (tx, ty) in s["trail"][::4]:
            lx = road.lateral(tx, ty)
            mc.create_oval(ty / L_total * mw - 1, 23 + lx * 1.5 - 1, ty / L_total * mw + 1, 23 + lx * 1.5 + 1, fill="#2ecc71", outline="")
        mc.create_text(4, 4, text="đường đi toàn cảnh (0 → %d m)" % L_total, fill="#aaa", anchor="nw", font=("Segoe UI", 7))

    def update(self, s: dict):
        # banner
        if s["fake"]:
            self.banner.config(text="⚠ TELEMETRY GIẢ — KHÔNG PHẢI PHẦN CỨNG", bg="#e65100", fg="white")
        elif s.get("stale"):
            self.banner.config(text=f"⚠ DỮ LIỆU ESP32 CŨ ({s['age_ms']:.0f} ms) — nếu quá {self.cfg['usb']['loss_timeout_ms']} ms mô phỏng đóng băng, ca bị hủy",
                               bg="#e65100", fg="white")
        else:
            ok = s["tele"] is not None and not s["frozen"]
            self.banner.config(text=("MOCK ESP32 — KHÔNG PHẢI PHẦN CỨNG" if s.get("mock") else "USB ESP32 THẬT") if ok
                               else "CHƯA CÓ TELEMETRY USB HỢP LỆ — xe ảo đóng băng",
                               bg=("#e65100" if s.get("mock") else "#1b5e20") if ok else "#b71c1c", fg="white")
        subs = list(self.cfg["_warnings"])
        if self.warn_layout:
            subs.append(self.warn_layout)
        self.sub.config(text="\n".join(subs[:3]))
        self.draw(s)
        t = s["tele"]
        V = self.vars
        V["usb"].set(str(s["usb_status"]))
        V["ws"].set(str(s["ws_status"]) + (" | ĐANG GIỮ GA" if s["holding"] else ""))
        self._update_ctrl(s)
        V["age"].set("-" if s["age_ms"] is None else f"{s['age_ms']:.0f} ms")
        st = s["stats"]
        V["rate"].set(f"{st.accepted}/{st.seq_gaps}/{st.rejected}" if st else "-")
        if t is not None:
            d = t.d
            g = d.get
            V["mode"].set(str(g("mode")))
            V["drive"].set(str(g("drive")))
            V["speed"].set(str(g("speed")))
            V["pwm"].set(str(t.pwm_applied) + ("" if "pwmPct" in d else " (suy ra)"))
            V["servo"].set(f"{g('servo')}/{g('servoTarget')}")
            V["wheel"].set(str(g("wheel")))
            V["phase"].set(str(g("adasPhase")))
            V["signal"].set(str(g("adasSignal")))
            V["demo"].set(f"{g('demoEnabled')}/{g('demoStopLatched')}")
            V["pi"].set(f"{g('piOnline')}/{g('piAgeMs', '-')}")
            V["assist"].set(f"{g('assistAgeMs', '-')}/{g('assistCount', '-')}")
            V["stopr"].set(str(g("stopReason", "-")))
            V["fw"].set(f"{g('fw', '-')}/{g('usbProto', '-')}")
            V["boot"].set(f"{g('boot', '-')}/{g('seq', '-')}")
        ego = s["ego"]
        V["v"].set(f"{ego['v']:.2f}")
        V["delta"].set(f"{math.degrees(ego['delta']):+.1f}")
        tr = s["truth"]
        if tr:
            off = tr.lane_offset[tr.lane]
            V["lane"].set(f"{tr.lane} / {off:+.2f} m")
            V["gap"].set("-" if tr.front_gap is None else f"{tr.front_gap:.1f} m ({tr.front_id})")
            V["col"].set(f"{tr.collision or 'không'} / {'CÓ' if tr.out_of_road else 'không'}")
        V["dist"].set(f"{ego['dist']:.1f} m")
        self.led.delete("all")
        L = s.get("lights")
        self.led.create_text(4, 4, text="Đèn tức thời ESP32 (GPIO21/47)" + ("" if L and L["exact"] else " — suy ra từ cờ"),
                             anchor="nw", fill="#ccc", font=("Segoe UI", 7))
        for i, on in enumerate((L and L["L"], L and L["R"])):
            self.led.create_oval(10 + i * 40, 14, 34 + i * 40, 32, fill="#ff3b30" if on else "#4b1d1b", outline="#999")
        # run panel
        self.opl.config(text=s["pending_op"][0] if s["pending_op"] else "")
        if s["pending_op"]:
            self.opb.pack(anchor="w")
        else:
            self.opb.pack_forget()
        self.verdict.config(text=s["verdict_text"], fg=s["verdict_color"])
        self.btn_usb.config(text="Ngắt USB" if s["usb_status"] in ("open", "FAKE") else "Kết nối USB")
        self.btn_ws.config(text="Ngắt ESP32" if s["ws_status"] == "open" else "Kết nối ESP32")
        for m in s["new_messages"]:
            self.log(m)

    def _update_ctrl(self, s: dict):
        c = s["ctrl"]
        V = self.vars
        NA = "chưa có dữ liệu"
        mock = " [MOCK]" if s.get("mock") else ""
        V["c_link"].set(c["ws_status"] + mock + (f" | phiên {c['session']} #{c['seq']}" if c["session"] else ""))
        a = c["esp_age_ms"]
        V["c_esp"].set(("TƯƠI" if c["esp_fresh"] else "MẤT DỮ LIỆU ESP32 — xe ảo đóng băng")
                       + (f" ({a:.0f} ms)" if a is not None else " (chưa có gói)"))
        if c["mode"] == "phone":
            V["c_req"].set("do điện thoại (app không gửi)")
            V["c_motor"].set("app không gửi lệnh nào")
        else:
            V["c_req"].set(f"{c['req_throttle']}% " + ("(đang giữ)" if c["held"] else "(thả = 0)") + f" | mức {c['req_level']}%")
            V["c_motor"].set(c["last_cmd"] or ("FAKE" if c["fake"] else NA))
        V["c_pwm"].set(NA if c["esp_pwm"] is None else f"{c['esp_pwm']}% (drive={c['esp_drive']}, servo={c['esp_servo']})")
        V["c_steer"].set(NA if c["esp_mode"] is None else ("AUTO = bám làn" if c["esp_mode"] == "AUTO" else "MANUAL = lái tay"))
        ph = c["esp_phase"]
        V["c_limit"].set(NA if ph is None else {"CLEAR": "không", "SLOW93": "ĐANG GIẢM (93)", "SLOW80": "ĐANG GIẢM (80)",
                                                "STOP": "DỪNG"}.get(ph, ph) + (f" — {c['esp_stop']}" if c["esp_stop"] else ""))
        V["c_diag"].set(NA if ph is None else str(ph))
        self.c_reason.config(text="")
        self.notice.config(text=c["notice"] + ("  [chờ nhả ga]" if c["need_release"] and not c["notice"] else ""))
        self.btn_thr.config(bg="#1b5e20" if c["held"] else "#2e7d32", text="ĐANG GA..." if c["held"] else "GIỮ GA (nhấn giữ)")
        self.steer_bar.delete("all")
        self.steer_bar.create_line(75, 0, 75, 18, fill="#888")
        x = 75 + c["steer_req"] * 70
        self.steer_bar.create_rectangle(min(75, x), 4, max(75, x), 14, fill="#ffb300", outline="")
        if self.assist_var.get() != c["assist_on"]:
            self.assist_var.set(c["assist_on"])

    def set_results(self, results: list[dict]):
        self.tree.delete(*self.tree.get_children())
        for r in results:
            lat = r.get("latency_ms") or []
            self.tree.insert("", "end", values=(r["case"], r["verdict"] + (" (FAKE)" if r.get("fake") else ""),
                                                f"{max(lat):.0f} ms" if lat else "-", r["reason"][:140]))
