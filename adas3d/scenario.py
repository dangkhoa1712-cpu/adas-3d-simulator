"""Independent test cases (scene + laptop test commands + scoring checks).

Laptop commands here are ONLY what an operator could send through the phone WebSocket
(whitelisted in ws_commander). They never carry scene truth; the Pi sees only camera images.
Distances are simulation data used for scoring, not measurements made by the Pi.

A step fires once, either at time `at` (s after Start) or when telemetry matches `when`
(+ `delay`). `op` steps show an instruction to the human operator and record a mark when
the operator confirms.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .world import Obstacle, RoadSpec, SceneConfig


@dataclass
class Scenario:
    id: str
    title: str
    description: str
    scene: SceneConfig
    duration_s: float
    steps: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    mode: str = "MANUAL"              # expected control mode for the case
    adas: bool = True                 # demo (ADAS) enabled
    target_lane: str = "keep_new"     # keep_new | return_original  (explicit per case)
    operator_notes: list[str] = field(default_factory=list)
    needs_ext_firmware: bool = True
    auto_end_stopped_s: float | None = None
    calibration: str | None = None
    motion: bool = True               # commands that make the real motors turn


def _o(i, kind, lane, ahead, speed=0.0, color=None, lateral=0.0, cut=None):
    return Obstacle(id=i, kind=kind, lane=lane, ahead_m=ahead, speed=speed, color=color, lateral_m=lateral, cut=cut)


def _scene(sid, obs, seed=1, start_lane=1, desc="", gap=None, length=None, curve=None, offset=0.0, bias=0.0):
    road = RoadSpec(marking_gap=gap, curve=curve)
    if length:
        road.length = float(length)
    return SceneConfig(id=sid, road=road, start_lane=start_lane, obstacles=obs, seed=seed, description=desc,
                       start_offset_m=offset, steer_bias_deg=bias)


def _arm_steps(manual: bool, adas: bool, speed=100, hold_at=2.0):
    s = [{"at": 0.2, "cmds": ["DEMO,ON" if adas else "DEMO,OFF"], "name": "arm"}]
    if manual:
        s += [{"at": 0.6, "cmds": ["MODE,MANUAL"]}, {"at": 1.0, "cmds": [f"SPEED,{speed}"]},
              {"at": hold_at, "cmds": ["DRIVE,F"], "name": "hold_start"}]
    else:
        # V4 refuses AUTO (ERR,AUTO_NOT_READY) unless ADAS is on, unlatched and a fresh Pi CLEAR (<400 ms)
        # exists: retry every 0.5 s until the ESP32 reports AUTO (max 8 s). Pi must be running.
        s += [{"at": 1.0, "cmds": ["MODE,AUTO"], "name": "auto_on", "retry_s": 8.0, "until_mode": "AUTO"}]
    return s


def _common_checks(extra_needs=()):
    return [{"id": "telemetry", "type": "telemetry", "needs": ["seq", "ms", "boot", "pwmPct", "ledL", "ledR"] + list(extra_needs)},
            {"id": "no_collision", "type": "no_collision"},
            {"id": "on_road", "type": "on_road"}]


# --------------------------------------------------------------------------- library
def build_library(front: dict | None = None) -> dict[str, Scenario]:
    """`front` (optional) adds scenario D_USER: one obstacle ahead whose position/speed/kind you choose
    (CLI: --front-ahead / --front-speed / --front-kind / --block)."""
    L: dict[str, Scenario] = {}

    def add(s: Scenario):
        L[s.id] = s

    # ---- calibration ---------------------------------------------------------
    add(Scenario(
        "T_LR", "Kiểm tra chiều rẽ trái/phải (hiệu chỉnh)",
        "Xe chạy PWM 80 trên giá với lái bên 'servo>90'. Người điều khiển nhìn bánh trước thật để xác nhận chiều.",
        _scene("clear", [], desc="road only"), 14.0,
        [{"at": 0.2, "cmds": ["DEMO,OFF"]}, {"at": 0.6, "cmds": ["MODE,MANUAL"]},
         {"at": 1.0, "cmds": ["SPEED,80"]}, {"at": 1.5, "cmds": ["STEER,-45"], "name": "steer_servo_high"},
         {"at": 2.0, "cmds": ["DRIVE,F"], "name": "hold_start"},
         {"at": 8.0, "cmds": ["DRIVE,S"]}, {"at": 8.6, "cmds": ["STEER,0"]}],
        [{"id": "telemetry", "type": "telemetry"}], mode="MANUAL", adas=False,
        operator_notes=["Quan sát bánh trước THẬT khi servo >90° (lệnh STEER,-45): quay sang trái hay phải?"],
        needs_ext_firmware=False, calibration="steer_dir"))

    # ---- M cases (MANUAL) --------------------------------------------------------
    add(Scenario(
        "M0", "MANUAL, ADAS tắt, có vật cản: không can thiệp theo hình ảnh",
        "ADAS demo tắt. Xe giữ PWM 100 tiến thẳng về phía xe chậm; hệ thống không được giảm tốc/né.",
        _scene("m0", [_o("lead", "truck", 1, 60, 0.0)]), 16.0,
        _arm_steps(True, False, 100) + [{"at": 15.0, "cmds": ["DRIVE,S"]}],
        [{"id": "no_intervention", "type": "no_intervention", "speed": 100}] + _common_checks()[:1],
        adas=False, auto_end_stopped_s=None))
    # collision with the parked truck is expected to be possible in M0 (no ADAS); do not score it
    L["M0"].checks = [c for c in L["M0"].checks if c["id"] != "no_collision"]

    add(Scenario(
        "M1", "MANUAL giữ tiến, đường trống",
        "ADAS bật, đường thông thoáng, giữ tiến PWM 100: không giảm tốc, không né nhầm.",
        _scene("clear", []), 24.0,
        _arm_steps(True, True, 100) + [{"at": 22.0, "cmds": ["DRIVE,S"]}],
        [{"id": "clear_road", "type": "no_adas_action"}, {"id": "moved", "type": "moved", "min_m": 40}] + _common_checks()))

    add(Scenario(
        "M2", "MANUAL giữ tiến: ADAS giảm 100 → 93 → 80",
        "Xe tải chậm phía trước cùng làn; ADAS cần giảm theo thứ tự 93 rồi 80.",
        _scene("m2", [_o("lead", "truck", 1, 75, 2.5)]), 30.0,
        _arm_steps(True, True, 100),
        [{"id": "pwm_order", "type": "pwm_order", "expected": [100, 93, 80]},
         {"id": "blink", "type": "blink_per_decrease"},
         {"id": "cap", "type": "pwm_cap", "chosen": 100}] + _common_checks(),
        auto_end_stopped_s=4.0))

    add(Scenario(
        "M3", "MANUAL giữ tiến: né đúng bên (trái trống), ổn định giữa làn mục tiêu",
        "Xe đỗ cùng làn, làn phải bị chắn, làn trái trống. Mục tiêu: GIỮ làn mới (làn trái).",
        _scene("m3", [_o("lead", "car", 1, 70), _o("right_block", "truck", 2, 55)]), 40.0,
        _arm_steps(True, True, 100),
        [{"id": "avoid_left", "type": "avoid_side", "side": "left"},
         {"id": "signal_left", "type": "signal_blink", "side": "left"},
         {"id": "final_lane", "type": "final_lane", "policy": "keep_new", "hold_s": 2.0}] + _common_checks(),
        target_lane="keep_new"))

    add(Scenario(
        "M4", "MANUAL: hai bên bị chắn → dừng",
        "Vật cản phía trước, cả hai làn bên bị chắn.",
        _scene("m4", [_o("lead", "car", 1, 60), _o("left_block", "car", 0, 52), _o("right_block", "truck", 2, 52)]), 30.0,
        _arm_steps(True, True, 100),
        [{"id": "stop", "type": "stop_after", "trigger": {"type": "phase", "phases": ["STOP"]}, "max_ms": 300,
          "require_latched": True, "needs": ["demoStopLatched"]},
         {"id": "stay", "type": "stay_stopped", "after": {"type": "phase", "phases": ["STOP"]}, "hold_s": 4.0},
         {"id": "stop_lamp", "type": "stop_lamp", "after": {"type": "phase", "phases": ["STOP"]}}] + _common_checks(),
        auto_end_stopped_s=6.0))

    add(Scenario(
        "M5", "MANUAL: nhả tiến giữa lúc né → dừng, trả lái giữa",
        "Khi ESP32 báo pha né, nhả nút tiến sau 0,3 s.",
        _scene("m5", [_o("lead", "car", 1, 70), _o("right_block", "truck", 2, 55)]), 40.0,
        _arm_steps(True, True, 100) + [{"when": {"phase": ["LEFT", "RIGHT"]}, "delay": 0.3,
                                        "cmds": ["DRIVE,S"], "name": "release_mid_avoid"}],
        [{"id": "release", "type": "release", "after": {"type": "step", "name": "release_mid_avoid"}},
         {"id": "no_brake_lamp", "type": "no_brake_lamp", "after": {"type": "step", "name": "release_mid_avoid"}}] + _common_checks(),
        auto_end_stopped_s=5.0))

    add(Scenario(
        "M6", "Tốc độ áp dụng không vượt mức chọn hoặc cap ADAS",
        "Người lái chọn PWM 93; xe tải chậm phía trước kích hoạt các cap ADAS.",
        _scene("m6", [_o("lead", "truck", 1, 75, 2.5)]), 30.0,
        _arm_steps(True, True, 93),
        [{"id": "cap", "type": "pwm_cap", "chosen": 93}] + _common_checks(), auto_end_stopped_s=4.0))

    add(Scenario(
        "M7", "MANUAL: yêu cầu lùi khi ADAS bật → không chạy lùi",
        "Gửi DRIVE,R (và KEEP không được tạo ra cho lùi).",
        _scene("clear", []), 10.0,
        [{"at": 0.2, "cmds": ["DEMO,ON"]}, {"at": 0.6, "cmds": ["MODE,MANUAL"]}, {"at": 1.0, "cmds": ["SPEED,80"]},
         {"at": 2.0, "cmds": ["DRIVE,R"], "name": "reverse_req"}, {"at": 6.0, "cmds": ["DRIVE,S"]}],
        [{"id": "no_reverse", "type": "no_reverse"}] + _common_checks()))

    add(Scenario(
        "M8", "MANUAL: ngừng KEEP (WebSocket còn mở) → dừng",
        "Đang giữ tiến thì laptop ngừng KEEP mà không gửi DRIVE,S. ESP32 phải dừng sau MANUAL_TIMEOUT (600 ms).",
        _scene("clear", []), 20.0,
        _arm_steps(True, True, 100) + [{"at": 10.0, "pause_keep": True, "name": "pause_keep"}],
        [{"id": "keep_timeout_stop", "type": "stop_after", "trigger": {"type": "step", "name": "pause_keep"},
          "max_ms": "manual", "needs": []},
         {"id": "stay", "type": "stay_stopped", "after": {"type": "step", "name": "pause_keep"}, "hold_s": 3.0, "domain": "esp_exec"}]
        + _common_checks(), auto_end_stopped_s=5.0))

    add(Scenario(
        "M8B", "MANUAL: mất kết nối WebSocket → dừng",
        "Đang giữ tiến thì laptop đóng WebSocket. ESP32 dừng ngay khi ngắt kết nối.",
        _scene("clear", []), 20.0,
        _arm_steps(True, True, 100) + [{"at": 10.0, "ws_drop": True, "name": "ws_drop"}],
        [{"id": "ws_drop_stop", "type": "stop_after", "trigger": {"type": "step", "name": "ws_drop"},
          "max_ms": "manual"},
         {"id": "stay", "type": "stay_stopped", "after": {"type": "step", "name": "ws_drop"}, "hold_s": 3.0}] + _common_checks(),
        auto_end_stopped_s=5.0))

    add(Scenario(
        "M9", "MANUAL: ảnh quá hạn → dừng, không tự chạy lại khi ảnh mới xuất hiện",
        "Đang giữ tiến, người điều khiển che camera / dừng nhận diện ~6 s rồi bỏ che; xe không được tự chạy lại.",
        _scene("clear", []), 36.0,
        _arm_steps(True, True, 100) + [
            {"at": 8.0, "op": "Che ống kính camera Pi HOẶC tạm dừng chương trình nhận diện, rồi bấm 'Đã thực hiện'.", "mark": "image_stale"},
        ],
        [{"id": "stale_stop", "type": "stop_after", "trigger": {"type": "mark", "name": "image_stale"},
          "max_ms": 1500, "domain": "recognition_or_decision"},
         {"id": "no_resume", "type": "stay_stopped", "after": {"type": "mark", "name": "image_stale"}, "hold_s": None,
          "domain": "esp_exec"}] + _common_checks(),
        operator_notes=["Bấm 'Đã thực hiện' NGAY khi vừa che (mốc thủ công có sai số thao tác người). Sau khi bỏ che, quan sát: xe KHÔNG được tự chạy lại (bản firmware hiện tại khóa STOP, cần reset)."],
        auto_end_stopped_s=None))

    # ---- A cases (AUTO) ----------------------------------------------------------
    add(Scenario(
        "A1", "AUTO: giảm tốc 93 rồi 80 khi tiến gần xe chậm",
        "Xe tải chậm cùng làn; PWM phải giảm theo 100→93→80 (đèn hậu nháy hai lần mỗi lần giảm).",
        _scene("a1", [_o("lead", "truck", 1, 75, 2.5)]), 30.0,
        _arm_steps(False, True), [{"id": "pwm_order", "type": "pwm_order", "expected": [100, 93, 80]},
                                  {"id": "blink", "type": "blink_per_decrease"}] + _common_checks(),
        mode="AUTO", auto_end_stopped_s=4.0))

    add(Scenario(
        "A2", "AUTO: vật cản phía trước, bên trái trống → né trái",
        "Mục tiêu sau né: GIỮ làn mới (làn trái).",
        _scene("a2", [_o("lead", "car", 1, 70), _o("right_block", "truck", 2, 55)]), 50.0,
        _arm_steps(False, True),
        [{"id": "avoid_left", "type": "avoid_side", "side": "left"},
         {"id": "signal_left", "type": "signal_blink", "side": "left"},
         {"id": "lane_change", "type": "lane_change"},
         {"id": "hold_new_lane", "type": "lane_hold_after_avoid", "side": "left", "min_hold_s": 8.0},
         {"id": "clearance", "type": "min_clearance", "min_m": 0.3},
         {"id": "final_lane", "type": "final_lane", "policy": "keep_new", "hold_s": 2.0}] + _common_checks(),
        mode="AUTO", target_lane="keep_new"))

    add(Scenario(
        "A3", "AUTO: vật cản phía trước, bên phải trống → né phải",
        "Mục tiêu sau né: GIỮ làn mới (làn phải).",
        _scene("a3", [_o("lead", "car", 1, 70), _o("left_block", "truck", 0, 55)]), 50.0,
        _arm_steps(False, True),
        [{"id": "avoid_right", "type": "avoid_side", "side": "right"},
         {"id": "signal_right", "type": "signal_blink", "side": "right"},
         {"id": "lane_change", "type": "lane_change"},
         {"id": "hold_new_lane", "type": "lane_hold_after_avoid", "side": "right", "min_hold_s": 8.0},
         {"id": "clearance", "type": "min_clearance", "min_m": 0.3},
         {"id": "final_lane", "type": "final_lane", "policy": "keep_new", "hold_s": 2.0}] + _common_checks(),
        mode="AUTO", target_lane="keep_new"))

    add(Scenario(
        "A4", "AUTO: vật cản gần, hai bên bị chắn → dừng",
        "Cả ba làn bị chắn phía trước.",
        _scene("a4", [_o("lead", "car", 1, 60), _o("left_block", "car", 0, 52), _o("right_block", "truck", 2, 52)]), 30.0,
        _arm_steps(False, True),
        [{"id": "stop", "type": "stop_after", "trigger": {"type": "phase", "phases": ["STOP"]}, "max_ms": 300,
          "require_latched": True},
         {"id": "stay", "type": "stay_stopped", "after": {"type": "phase", "phases": ["STOP"]}, "hold_s": 4.0},
         {"id": "stop_lamp", "type": "stop_lamp", "after": {"type": "phase", "phases": ["STOP"]}},
         {"id": "clearance", "type": "min_clearance", "min_m": 0.3}] + _common_checks(),
        mode="AUTO", auto_end_stopped_s=6.0))

    add(Scenario(
        "A5", "AUTO: đường thông thoáng → không giảm tốc / né nhầm",
        "Không có vật cản trong 30 s.",
        _scene("clear", []), 30.0, _arm_steps(False, True),
        [{"id": "clear_road", "type": "no_adas_action"}, {"id": "moved", "type": "moved", "min_m": 60}] + _common_checks(),
        mode="AUTO"))

    add(Scenario(
        "A6", "AUTO: mất dữ liệu Pi → dừng trong timeout",
        "Xe đang chạy AUTO; người điều khiển tắt chương trình Pi (Ctrl+C) lúc ~10 s.",
        _scene("clear", []), 24.0,
        _arm_steps(False, True) + [{"at": 10.0, "op": "Tắt chương trình Pi NGAY (Ctrl+C trên Pi) rồi bấm 'Đã thực hiện'.", "mark": "pi_loss"}],
        [{"id": "pi_loss_stop", "type": "stop_after", "trigger": {"type": "last_assist"}, "fallback_mark": "pi_loss",
          "max_ms": "auto", "require_latched": False},
         {"id": "stay", "type": "stay_stopped", "after": {"type": "last_assist"}, "hold_s": 3.0}] + _common_checks(),
        mode="AUTO", auto_end_stopped_s=5.0,
        operator_notes=["Chương trình Pi phải được chạy bình thường trước khi bấm Bắt đầu."]))

    add(Scenario(
        "A7", "AUTO: người lái can thiệp → chuyển MANUAL",
        "Lúc ~10 s laptop gửi lệnh tay STEER,0 như điện thoại; ESP32 phải về MANUAL.",
        _scene("clear", []), 20.0,
        _arm_steps(False, True) + [{"at": 10.0, "cmds": ["STEER,0"], "name": "manual_takeover"}],
        [{"id": "to_manual", "type": "mode_after", "after": {"type": "step", "name": "manual_takeover"},
          "mode": "MANUAL", "max_ms": 500}] + _common_checks(),
        mode="AUTO", auto_end_stopped_s=5.0))

    add(Scenario(
        "A8", "AUTO: STOP từ điện thoại → không tự chạy lại",
        "Lúc ~10 s laptop gửi STOP (như nút STOP trên điện thoại). Scene vẫn thông thoáng.",
        _scene("clear", []), 26.0,
        _arm_steps(False, True) + [{"at": 10.0, "cmds": ["STOP"], "name": "stop_cmd"}],
        [{"id": "stop", "type": "stop_after", "trigger": {"type": "cmd", "prefix": "STOP"}, "max_ms": "immediate",
          "require_latched": True},
         {"id": "stay", "type": "stay_stopped", "after": {"type": "cmd", "prefix": "STOP"}, "hold_s": 10.0, "require_latched": True},
         {"id": "stop_lamp", "type": "stop_lamp", "after": {"type": "cmd", "prefix": "STOP"}}] + _common_checks(),
        mode="AUTO"))

    add(Scenario(
        "A9", "Sau khóa STOP, CLEAR không mở khóa",
        "Sau STOP, đường vẫn thông thoáng nên Pi gửi CLEAR; khóa vẫn phải giữ và xe không chạy.",
        _scene("clear", []), 30.0,
        _arm_steps(False, True) + [{"at": 10.0, "cmds": ["STOP"], "name": "stop_cmd"}],
        [{"id": "latched_hold", "type": "stay_stopped", "after": {"type": "cmd", "prefix": "STOP"}, "hold_s": 15.0,
          "require_latched": True, "require_phase": "CLEAR"}] + _common_checks(),
        mode="AUTO", operator_notes=["Pi phải tiếp tục chạy (gửi CLEAR) trong lúc khóa."]))

    # ---- R cases -------------------------------------------------------------------
    add(Scenario(
        "R1", "Sau né, về giữa làn mục tiêu bằng các nhịp chỉnh",
        "Mục tiêu: QUAY VỀ làn ban đầu (làn giữa) sau khi vượt vật cản. "
        "Pi V2 hiện không có logic này nên kết quả FAIL/INCONCLUSIVE là kết quả đúng.",
        _scene("r1", [_o("lead", "car", 1, 60), _o("right_block", "truck", 2, 50)]), 55.0,
        _arm_steps(False, True),
        [{"id": "avoid_left", "type": "avoid_side", "side": "left"},
         {"id": "return_pulses", "type": "return_pulses"},
         {"id": "final_lane", "type": "final_lane", "policy": "return_original", "hold_s": 3.0}] + _common_checks(),
        mode="AUTO", target_lane="return_original"))

    add(Scenario(
        "R2", "Mất làn trong lúc trở về giữa → dừng",
        "Vạch kẻ biến mất 25 m sau khi vượt vật cản. Pi V2 dùng mặt nạ vùng đường, có thể không phản ứng: nếu vậy "
        "kết quả phải ghi đúng là không dừng.",
        _scene("r2", [_o("lead", "car", 1, 60), _o("right_block", "truck", 2, 50)], gap=(90.0, 140.0)), 55.0,
        _arm_steps(False, True),
        [{"id": "lane_loss_stop", "type": "stop_after", "trigger": {"type": "phase", "phases": ["STOP", "WAIT"]},
          "max_ms": 500}] + _common_checks(),
        mode="AUTO", auto_end_stopped_s=5.0))

    # ---- same-direction extension (see docs/TEST_PLAN_SAME_DIRECTION.md) --------------------------
    # Scope: one-way 3-lane road, ego starts in the middle lane, only the area in FRONT of the camera
    # is modelled (no traffic from behind, no oncoming traffic, no pedestrians/arbitrary objects).
    add(Scenario(
        "E1", "Đường trống 90 s: giữ làn và số lần dừng ngoài ý muốn (thẳng + cong nhẹ)",
        "Đường 3 làn cùng chiều, vạch rõ, không vật cản. Đoạn thẳng rồi đoạn cong nhẹ (R tối thiểu ≈ 340 m). "
        "Đo lệch tâm làn, hướng xe so với làn, số lần dừng không do lệnh/vật cản.",
        _scene("e1", [], length=1000.0, curve=(150.0, 300.0, 10.0),
               desc="empty 3-lane road, straight then gentle S-bend"), 90.0,
        _arm_steps(False, True),
        [{"id": "lane_keeping", "type": "lane_keeping", "min_m": 100.0},
         {"id": "no_stop", "type": "no_unexpected_stop", "min_m": 100.0}] + _common_checks(),
        mode="AUTO",
        operator_notes=["Pi phải chạy và gửi CLEAR trước khi bấm Bắt đầu. Ca kéo dài 90 s (thời gian ảo; quãng đường phụ thuộc bảng PWM→m/s giả định)."]))

    # ---- lane keeping (L cases): empty road, scored with lateral offset / heading vs the lane ------------
    lane_notes = ["Pi phải chạy và gửi CLEAR trước khi bấm Bắt đầu. Nếu model không thấy vạch, chỉnh [markings] trong config.toml "
                  "(độ rộng, độ sáng, kiểu vạch) rồi khởi động lại ứng dụng."]

    def lane_case(cid, title, desc, scene, dur, checks):
        add(Scenario(cid, title, desc, scene, dur, _arm_steps(False, True),
                     checks + _common_checks(), mode="AUTO", operator_notes=lane_notes))
    keep = [{"id": "lane_keeping", "type": "lane_keeping", "min_m": 100.0},
            {"id": "no_stop", "type": "no_unexpected_stop", "min_m": 100.0}]
    lane_case("L1", "Giữ làn: đường thẳng 60 s", "Đường thẳng 3 làn, không vật cản, xuất phát giữa làn.",
              _scene("l1", [], length=900.0), 60.0, keep)
    lane_case("L2R", "Giữ làn: đường cong nhẹ (cua phải rồi trái)", "Đường cong nhẹ, lệch ngang 10 m trên 300 m, bắt đầu cua phải.",
              _scene("l2r", [], length=900.0, curve=(150.0, 300.0, 10.0)), 70.0, keep)
    lane_case("L2L", "Giữ làn: đường cong nhẹ (cua trái rồi phải)", "Như L2R nhưng bắt đầu cua trái.",
              _scene("l2l", [], length=900.0, curve=(150.0, 300.0, -10.0)), 70.0, keep)
    for cid, off, side in (("L3R", 0.5, "phải"), ("L3L", -0.5, "trái")):
        lane_case(cid, f"Hội tụ về tâm làn: xuất phát lệch {abs(off)} m về bên {side}",
                  f"Xe xuất phát lệch tâm làn giữa {abs(off)} m về bên {side}, đường thẳng. Đo thời gian hội tụ (≤0,2 m, ≤2° trong 2 s).",
                  _scene(cid.lower(), [], length=900.0, offset=off), 45.0,
                  [{"id": "converge", "type": "lane_converge", "max_s": 10.0}] + keep)
    lane_case("L4", "Lệch lái hệ thống +0,5° (kiểm tra steer_offset)",
              "Xe ảo có sai số lái cố định 0,5° góc bánh (về bên trái) mà ESP/Pi không biết. Bộ giữ làn phải bù; đo lệch tâm ổn định "
              "10 s cuối (dấu cho biết hướng trôi).",
              _scene("l4", [], length=900.0, bias=0.5), 60.0,
              [{"id": "steady", "type": "steady_offset", "max_m": 0.3}] + keep)

    # ---- stop before collision: static obstacle at several distances (both side lanes blocked, so no avoidance) ----
    for sid, dist in (("S1", 80.0), ("S2", 45.0), ("S3", 25.0)):
        add(Scenario(
            sid, f"Dừng trước vật cản đỗ cùng làn, cách {dist:.0f} m (hai bên chắn)",
            f"Ô tô đỗ cùng làn cách {dist:.0f} m, hai làn bên bị chắn nên không có lối né. AUTO phải giảm tốc rồi dừng trước vật cản "
            "(khoảng cách thân xe tối thiểu 0,3 m) và giữ khóa. So sánh S1/S2/S3 cho biết cự ly tối thiểu mà bộ Pi–ESP còn kịp dừng.",
            _scene(sid.lower(), [_o("lead", "car", 1, dist), _o("left_block", "car", 0, dist - 8.0),
                                 _o("right_block", "truck", 2, dist - 8.0)]), 40.0,
            _arm_steps(False, True),
            [{"id": "clearance", "type": "min_clearance", "min_m": 0.3},
             {"id": "stay", "type": "stay_stopped", "after": {"type": "phase", "phases": ["STOP"]}, "hold_s": 3.0}] + _common_checks(),
            mode="AUTO", auto_end_stopped_s=6.0))

    add(Scenario(
        "C1", "Hiệu chuẩn khoảng cách: xe đỗ phía trước cách 80 m, AUTO tiến tới",
        "Chỉ để lấy số liệu: so sánh khoảng hở thật (trajectory.csv, cột front_gap) với đáy hộp phát hiện Pi ghi trong log để đặt lại "
        "các ngưỡng 58/72/82/92 % chiều cao ảnh. Cần đồng hồ Pi và laptop trùng nhau (NTP) hoặc một mốc chung. Chỉ chấm va chạm và khoảng hở.",
        _scene("c1", [_o("lead", "car", 1, 80.0), _o("left_block", "car", 0, 72.0), _o("right_block", "truck", 2, 72.0)]), 45.0,
        _arm_steps(False, True),
        [{"id": "clearance", "type": "min_clearance", "min_m": 0.3}] + _common_checks(),
        mode="AUTO", auto_end_stopped_s=5.0,
        operator_notes=["Ghi lại thời điểm bấm Bắt đầu cùng giờ của Pi để ghép số liệu."]))

    add(Scenario(
        "D1", "Xe chạy chậm phía trước cùng làn: giảm tốc, giữ khoảng cách",
        "Một ô tô chạy 4 m/s phía trước cùng làn, hai làn bên trống. Đo khoảng cách nhỏ nhất và thứ tự giảm PWM. "
        "Chỉnh vị trí/tốc độ vật cản bằng ca D_USER (CLI --front-ahead/--front-speed).",
        _scene("d1", [_o("lead", "car", 1, 60, 4.0)]), 45.0,
        _arm_steps(False, True),
        [{"id": "pwm_order", "type": "pwm_order", "expected": [100, 93]},
         {"id": "clearance", "type": "min_clearance", "min_m": 0.3}] + _common_checks(),
        mode="AUTO", auto_end_stopped_s=5.0))

    add(Scenario(
        "X1", "Xe cắt vào làn trước mặt, hai bên chắn → phải dừng khẩn cấp",
        "Ô tô ở làn phải (chậm, 2 m/s) cắt vào làn giữa trong 2 s khi cách xe ~28 m (hoặc ở 12 s nếu xe chưa tới); làn trái có xe đỗ, làn phải có xe tải phía "
        "trước nên không có lối né. Xe cắt vào luôn nằm trong tầm nhìn camera. Cần dừng trước vật cản; ESP phải dừng và giữ khóa.",
        _scene("x1", [_o("cutter", "car", 2, 40, 2.0, cut={"when_ahead_m": 28.0, "at_s": 12.0, "to_lane": 1, "duration_s": 2.0}),
                      _o("left_block", "car", 0, 45), _o("right_block", "truck", 2, 70)]), 40.0,
        _arm_steps(False, True),
        [{"id": "stops_clear", "type": "stops_clear", "after": {"type": "world", "name": "cut_in_start"}, "min_m": 0.3},
         {"id": "clearance", "type": "min_clearance", "min_m": 0.3}] + _common_checks(),
        mode="AUTO", auto_end_stopped_s=6.0))

    for vid, vmode, vtitle in (("V1", "freeze", "Hình ảnh camera bị đóng băng"), ("V2", "black", "Ống kính bị che (hình đen)")):
        add(Scenario(
            vid, f"Mất hình ảnh: {vtitle} → dừng, không tự chạy lại",
            f"Xe chạy trên đường trống; ở 12 s mô phỏng {'đóng băng khung hình' if vmode == 'freeze' else 'che đen khung hình'} "
            "(do phần mềm, không cần thao tác tay), khôi phục ở 20 s. ESP32 phải dừng và không tự chạy lại. "
            "Mốc đo là thời điểm laptop ra lệnh mất hình.",
            _scene(vid.lower(), [], length=900.0), 40.0,
            _arm_steps(False, True) + [{"at": 12.0, "vision": vmode, "name": "vision_loss"},
                                       {"at": 20.0, "vision": "normal", "name": "vision_back"}],
            [{"id": "vision_stop", "type": "stop_after", "trigger": {"type": "vision"}, "max_ms": 1500,
              "domain": "recognition_or_decision"},
             {"id": "no_resume", "type": "stay_stopped", "after": {"type": "vision"}, "hold_s": None,
              "domain": "esp_exec"}] + _common_checks(),
            mode="AUTO", auto_end_stopped_s=12.0,
            operator_notes=["Pi chạy bình thường (nhận ảnh từ camera quay màn hình). Hình bị mất do phần mềm trong cửa sổ camera."]))

    if front:
        blk = front.get("block", "none")
        obs = [_o("front", front.get("kind", "car"), 1, float(front.get("ahead", 60.0)), float(front.get("speed", 0.0)))]
        if blk in ("left", "both"):
            obs.append(_o("left_block", "truck", 0, max(10.0, float(front.get("ahead", 60.0)) - 8.0)))
        if blk in ("right", "both"):
            obs.append(_o("right_block", "truck", 2, max(10.0, float(front.get("ahead", 60.0)) - 8.0)))
        add(Scenario(
            "D_USER", "Vật cản phía trước do người dùng chỉnh",
            f"Vật cản {front.get('kind', 'car')} cách {front.get('ahead', 60.0)} m, tốc độ {front.get('speed', 0.0)} m/s, "
            f"làn bên bị chắn: {blk}. Không có tiêu chí đúng/sai về hành vi: chỉ đo va chạm và khoảng cách nhỏ nhất.",
            _scene("d_user", obs, desc="user-defined front obstacle"), 45.0,
            _arm_steps(False, True),
            [{"id": "clearance", "type": "min_clearance", "min_m": 0.3}] + _common_checks(),
            mode="AUTO", auto_end_stopped_s=6.0))
    return L
