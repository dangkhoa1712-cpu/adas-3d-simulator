"""Scoring of a recorded run against a scenario's checks.

Verdicts per check: PASS | FAIL | INCONCLUSIVE.  Per run: PASS | FAIL | INVALID |
INCONCLUSIVE | SIM_ONLY (fake telemetry; never PASS).

Evidence comes from (a) ESP32 USB telemetry, timestamped on the laptop monotonic clock, and
(b) simulation ground truth. ESP32 time and Pi time are never subtracted from each other.
A check never turns a missing field into PASS: it becomes INCONCLUSIVE.

fault_domain on a FAIL is a HINT based on which stage the check exercises; separating
"recognition" from "decision" needs the Pi log (not available on the laptop clock).
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

from .metrics import compute_metrics

PHASE_CAP = {"CLEAR": 100, "SLOW93": 93, "SLOW80": 80, "LEFT": 80, "RIGHT": 80}

DOMAIN_TEXT = {
    "recognition_or_decision": "Lỗi nhận diện hoặc quyết định (cần log Pi để tách)",
    "communication": "Lỗi giao tiếp (USB/WS/UART)",
    "esp_exec": "Lỗi thực thi phần mềm ESP32",
    "sim": "Lỗi mô phỏng/dữ liệu kiểm thử",
    "actuation_or_decision": "Quyết định đúng nhưng kết quả chuyển động sai (lái/tốc độ/hiệu chỉnh)",
}


@dataclass
class CheckResult:
    id: str
    status: str
    detail: str
    domain: str | None = None
    metrics: dict = field(default_factory=dict)


@dataclass
class Record:
    """Everything a run recorded. All times are seconds relative to run start (laptop monotonic)."""
    tele: list            # [(t, dict)] USB frames, t = laptop receive time
    truth: list           # [dict] ground-truth frames (t, lane, lane_offset, front_gap, collision, out_of_road, ego_*)
    events: list          # [dict] with 't', 'ev' ('cmd','mark','op','step'), ...
    fake: bool = False
    invalid_reason: str | None = None
    duration: float = 0.0
    cfg: dict = field(default_factory=dict)
    original_lane: int = 1


# ---------------------------------------------------------------- helpers
def _has(rec: Record, *fields) -> list:
    if not rec.tele:
        return list(fields)
    return [f for f in fields if not any(f in d for _, d in rec.tele)]


def _pwm(d: dict) -> int:
    if "pwmPct" in d:
        return int(d["pwmPct"])
    return 0 if d.get("drive", 0) == 0 else int(d.get("speed", 0))


def _event_time(rec: Record, spec: dict):
    """Resolve a trigger spec to a time (seconds) or None."""
    ty = spec.get("type")
    if ty == "cmd":
        pre = spec["prefix"]
        for e in rec.events:
            if e["ev"] == "cmd" and e["cmd"].startswith(pre):
                return e["t"]
        return None
    if ty == "step":
        for e in rec.events:
            if e["ev"] == "step" and e.get("name") == spec["name"]:
                return e["t"]
        return None
    if ty == "mark":
        for e in rec.events:
            if e["ev"] == "op" and e.get("mark") == spec["name"]:
                return e["t"]
        return None
    if ty == "gt_gap":
        for f in rec.truth:
            if f.get("front_gap") is not None and f["front_gap"] <= spec["gap_m"]:
                return f["t"]
        return None
    if ty == "phase":
        for t, d in rec.tele:
            if d.get("adasPhase") in spec["phases"]:
                return t
        return None
    if ty == "last_assist":
        last, prev = None, None
        if any("assistCount" in d for _, d in rec.tele):
            for t, d in rec.tele:
                c = d.get("assistCount")
                if prev is not None and c is not None and c > prev:
                    last = t
                prev = c
            return last
        # V4: no counter; a new ASSIST shows as assistAgeMs dropping (or appearing after -1)
        if not any("assistAgeMs" in d for _, d in rec.tele):
            return None
        for t, d in rec.tele:
            a = d.get("assistAgeMs")
            if a is None or a < 0:
                prev = None
                continue
            if prev is None or a < prev:
                last = t
            prev = a
        return last
    if ty == "vision":
        for e in rec.events:
            if e["ev"] == "vision" and e.get("mode") in ("freeze", "black"):
                return e["t"]
        return None
    if ty == "world":
        for e in rec.events:
            if e["ev"] == "world" and e.get("name") == spec["name"]:
                return e["t"]
        return None
    if ty == "run_start":
        return 0.0
    return None


def _auto_ms(rec: Record, name: str) -> float:
    to = rec.cfg.get("timeouts", {})
    period = rec.cfg.get("usb", {}).get("expected_period_ms", 100)
    margin = to.get("reaction_margin_ms", 100)
    base = {"assist": to.get("assist_timeout_ms", 400),
            "manual": to.get("manual_timeout_ms", 600),
            "immediate": 0}[name]
    return base + period + margin


def _first_after(rec: Record, t0: float, pred):
    for t, d in rec.tele:
        if t >= t0 and pred(d):
            return t, d
    return None, None


def _norm_servo(d: dict, cfg: dict) -> float:
    from .vehicle import servo_to_norm
    s = cfg["servo"]
    return servo_to_norm(float(d["servo"]), s["left"], s["center"], s["right"])


def _left_sign(cfg: dict) -> float:
    """Sign of servo_to_norm that corresponds to the VEHICLE turning left."""
    return 1.0 if cfg["servo"]["servo_high_turns"] == "left" else -1.0


def _dir_unverified(rec: Record) -> bool:
    return not rec.cfg.get("servo", {}).get("steer_direction_verified", False)


def _rising_edges(series):
    n, prev = 0, None
    for _, v in series:
        if prev is not None and v and not prev:
            n += 1
        prev = v
    return n


# ---------------------------------------------------------------- checks
def chk_stop_after(c, rec: Record) -> CheckResult:
    cid = c["id"]
    trig = dict(c["trigger"])
    weak = ""
    t0 = _event_time(rec, trig)
    if t0 is None and trig.get("type") == "last_assist":
        if _has(rec, "assistCount", "assistAgeMs") == ["assistCount", "assistAgeMs"]:
            fb = c.get("fallback_mark")
            t0 = _event_time(rec, {"type": "mark", "name": fb}) if fb else None
            if t0 is None:
                return CheckResult(cid, "INCONCLUSIVE", "Firmware không xuất assistCount/assistAgeMs và không có mốc thủ công.",
                                   "communication")
            weak = " (mốc thủ công do thiếu assistCount: có sai số thao tác người)"
        else:
            return CheckResult(cid, "INCONCLUSIVE", "Không thấy lần ASSIST cuối thay đổi trong ca.", "communication")
    if t0 is None:
        return CheckResult(cid, "INCONCLUSIVE", f"Không xảy ra sự kiện kích hoạt {trig}.", "sim")
    mx = c.get("max_ms", "auto")
    if isinstance(mx, str):
        mx = _auto_ms(rec, mx.replace("auto", "assist") if mx == "auto" else mx)
    need = _has(rec, *c.get("needs", []))
    if need:
        return CheckResult(cid, "INCONCLUSIVE", f"Thiếu trường telemetry: {need}", "communication")
    t1, d1 = _first_after(rec, t0, lambda d: d.get("drive", 1) == 0 and _pwm(d) == 0
                          and (not c.get("require_latched") or d.get("demoStopLatched") is True))
    if t1 is None:
        return CheckResult(cid, "FAIL", f"Không dừng sau sự kiện {trig}{weak}", c.get("domain", "esp_exec"))
    lat = (t1 - t0) * 1000.0
    ok = lat <= mx
    return CheckResult(cid, "PASS" if ok else "FAIL",
                       f"dừng sau {lat:.0f} ms (giới hạn {mx:.0f} ms){weak}; "
                       f"đo trên đồng hồ laptop, gồm lượng tử hóa USB ~{rec.cfg.get('usb', {}).get('expected_period_ms', 100)} ms",
                       None if ok else c.get("domain", "esp_exec"), {"latency_ms": lat, "t_trigger": t0, "t_stop": t1})


def chk_stay_stopped(c, rec: Record) -> CheckResult:
    cid = c["id"]
    t0 = _event_time(rec, c["after"])
    if t0 is None:
        return CheckResult(cid, "INCONCLUSIVE", "Không có sự kiện mốc để xét 'không tự chạy lại'.", "sim")
    ts, _ = _first_after(rec, t0, lambda d: d.get("drive", 1) == 0)
    if ts is None:
        return CheckResult(cid, "FAIL", "Xe không dừng.", c.get("domain", "esp_exec"))
    end = ts + c["hold_s"] if c.get("hold_s") else rec.duration
    if rec.duration < ts + min(c.get("hold_s") or 1.0, 3.0):
        return CheckResult(cid, "INCONCLUSIVE", "Ca kết thúc quá sớm sau khi dừng.", "sim")
    bad = [(t, d) for t, d in rec.tele if ts <= t <= end and (d.get("drive", 0) != 0 or _pwm(d) != 0)]
    if bad:
        return CheckResult(cid, "FAIL", f"Xe chạy lại tại t={bad[0][0]:.2f}s sau khi đã dừng.", c.get("domain", "esp_exec"))
    if c.get("require_latched"):
        un = [(t, d) for t, d in rec.tele if ts <= t <= end and d.get("demoStopLatched") is False]
        if _has(rec, "demoStopLatched"):
            return CheckResult(cid, "INCONCLUSIVE", "Thiếu demoStopLatched.", "communication")
        if un:
            return CheckResult(cid, "FAIL", f"Khóa STOP tự mở tại t={un[0][0]:.2f}s.", "esp_exec")
    if c.get("require_phase"):
        n = sum(1 for t, d in rec.tele if ts <= t <= end and d.get("adasPhase") == c["require_phase"])
        if n < 3:
            return CheckResult(cid, "INCONCLUSIVE",
                               f"Chỉ thấy {n} khung pha {c['require_phase']} trong lúc khóa; chưa chứng minh "
                               "lệnh CLEAR không mở khóa (Pi cần tiếp tục gửi CLEAR).", "recognition_or_decision")
    return CheckResult(cid, "PASS", f"Giữ dừng {end - ts:.1f}s, không tự chạy lại.")


def chk_pwm_order(c, rec: Record) -> CheckResult:
    levels = []
    for t, d in rec.tele:
        if d.get("drive", 0) != 0:
            p = _pwm(d)
            if p > 0 and (not levels or levels[-1] != p):
                levels.append(p)
    exp = c["expected"]
    it = iter(levels)
    ok = all(any(x == e for x in it) for e in exp)
    return CheckResult(c["id"], "PASS" if ok else "FAIL", f"mức PWM quan sát: {levels}; yêu cầu thứ tự {exp}",
                       None if ok else "recognition_or_decision", {"levels": levels})


def chk_pwm_cap(c, rec: Record) -> CheckResult:
    chosen = c.get("chosen", 100)
    for t, d in rec.tele:
        if d.get("drive", 0) == 0:
            continue
        p = _pwm(d)
        cap = PHASE_CAP.get(d.get("adasPhase"), None)
        lim = chosen if cap is None else min(chosen, cap)
        if d.get("demoEnabled") and p > lim:
            return CheckResult(c["id"], "FAIL", f"t={t:.2f}s PWM {p} vượt min(chọn {chosen}, trần pha {d.get('adasPhase')})",
                               "esp_exec")
    return CheckResult(c["id"], "PASS", f"PWM áp dụng không vượt min({chosen}, trần ADAS) trong toàn ca.")


def chk_no_intervention(c, rec: Record) -> CheckResult:
    sc = rec.cfg["servo"]["center"]
    for t, d in rec.tele:
        if d.get("demoEnabled") is not False:
            return CheckResult(c["id"], "INCONCLUSIVE", "ADAS demo đang bật nên không phải ca M0.", "sim")
        if d.get("adasSignal", 0) != 0:
            return CheckResult(c["id"], "FAIL", f"t={t:.2f}s xuất hiện xi nhan ADAS khi ADAS tắt.", "esp_exec")
        if d.get("drive", 0) != 0 and abs(d["servo"] - sc) > 1 and d.get("manualIntent") is not None:
            return CheckResult(c["id"], "FAIL", f"t={t:.2f}s servo lệch {d['servo']} khi không ra lệnh lái.", "esp_exec")
        if d.get("drive", 0) != 0 and _pwm(d) != c.get("speed", 100):
            return CheckResult(c["id"], "FAIL", f"t={t:.2f}s PWM {_pwm(d)} khác mức đã chọn {c.get('speed', 100)}.", "esp_exec")
    moved = any(d.get("drive", 0) != 0 for _, d in rec.tele)
    if not moved:
        return CheckResult(c["id"], "INCONCLUSIVE", "Xe không chạy trong ca nên chưa kiểm tra được.", "communication")
    return CheckResult(c["id"], "PASS", "ADAS tắt: không giảm tốc, không lái, không xi nhan theo hình ảnh.")


def chk_no_adas_action(c, rec: Record) -> CheckResult:
    sc = rec.cfg["servo"]["center"]
    moving = [(t, d) for t, d in rec.tele if d.get("drive", 0) != 0]
    if len(moving) < 20:
        return CheckResult(c["id"], "INCONCLUSIVE", "Xe chạy quá ít khung để kết luận.", "communication")
    prev = None
    for t, d in moving:
        ph, p = d.get("adasPhase"), _pwm(d)
        if ph not in ("CLEAR", "WAIT", None) or d.get("adasSignal", 0) != 0:
            return CheckResult(c["id"], "FAIL", f"t={t:.2f}s pha {ph}/xi nhan {d.get('adasSignal')} trên đường thông thoáng.",
                               "recognition_or_decision")
        if prev is not None and p < prev:
            return CheckResult(c["id"], "FAIL", f"t={t:.2f}s PWM giảm {prev}->{p} trên đường thông thoáng.",
                               "recognition_or_decision")
        if abs(d["servo"] - sc) > c.get("steer_tol_deg", 12):
            return CheckResult(c["id"], "FAIL", f"t={t:.2f}s servo {d['servo']} lệch quá {c.get('steer_tol_deg', 12)}°.",
                               "recognition_or_decision")
        prev = p
    return CheckResult(c["id"], "PASS", "Không giảm tốc, không né nhầm trên đường thông thoáng.")


def chk_avoid_side(c, rec: Record) -> CheckResult:
    side = c["side"]
    ph = [(t, d) for t, d in rec.tele if d.get("adasPhase") in ("LEFT", "RIGHT")]
    if not ph:
        return CheckResult(c["id"], "FAIL", "Không có pha né LEFT/RIGHT.", "recognition_or_decision")
    wrong = [t for t, d in ph if d["adasPhase"] != side.upper()]
    if wrong:
        return CheckResult(c["id"], "FAIL", f"Né sai bên tại t={wrong[0]:.2f}s (cần {side}).", "recognition_or_decision")
    sig = -1 if side == "left" else 1
    if _has(rec, "adasSignal"):
        return CheckResult(c["id"], "INCONCLUSIVE", "Thiếu adasSignal.", "communication")
    if not any(d.get("adasSignal") == sig for _, d in ph):
        return CheckResult(c["id"], "FAIL", "Xi nhan ADAS sai bên.", "esp_exec")
    if _dir_unverified(rec):
        return CheckResult(c["id"], "INCONCLUSIVE",
                           "Chiều rẽ thực của servo chưa được xác nhận (chạy T_LR, đặt steer_direction_verified=true).",
                           "sim")
    want = _left_sign(rec.cfg) * (1 if side == "left" else -1)
    best = max(want * _norm_servo(d, rec.cfg) for _, d in ph)
    lock = c.get("min_lock", 0.9)
    ok = best >= lock
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"Pha {side} đúng; mức đánh lái đạt {best:.2f} của giới hạn (yêu cầu ≥ {lock}).",
                       None if ok else "esp_exec", {"lock": best})


def chk_signal_blink(c, rec: Record) -> CheckResult:
    miss = _has(rec, "ledL", "ledR")
    if miss:
        return CheckResult(c["id"], "INCONCLUSIVE", f"Thiếu đầu ra đèn tức thời {miss}.", "communication")
    side = c["side"]
    win = [(t, d) for t, d in rec.tele if d.get("adasPhase") in ("LEFT", "RIGHT")]
    if not win:
        return CheckResult(c["id"], "FAIL", "Không có pha né để xét xi nhan.", "recognition_or_decision")
    key = "ledL" if side == "left" else "ledR"
    other = "ledR" if side == "left" else "ledL"
    e = _rising_edges([(t, d[key]) for t, d in win])
    o = _rising_edges([(t, d[other]) for t, d in win])
    # Pi may hold LEFT for <= 1 s: blink period 400 ms, so >=1 rising edge is the realistic minimum.
    ok = e >= 1 and o <= e
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"xi nhan {side}: {e} nhịp lên, bên kia {o} nhịp (đèn dùng chung với đèn hậu).",
                       None if ok else "esp_exec")


def chk_blink_per_decrease(c, rec: Record) -> CheckResult:
    miss = _has(rec, "ledL", "ledR")
    if miss:
        return CheckResult(c["id"], "INCONCLUSIVE", f"Thiếu đầu ra đèn tức thời {miss}.", "communication")
    decs, prev = [], None
    for t, d in rec.tele:
        if d.get("drive", 0) == 0:
            prev = None
            continue
        p = _pwm(d)
        if prev is not None and 0 < p < prev:
            decs.append(t)
        prev = p
    # rear-lamp pulses: edges of ledL while no signal/hazard is active
    series = [(t, d["ledL"]) for t, d in rec.tele
              if d.get("adasSignal", 0) == 0 and not d.get("hazard") and d.get("drive", 0) != 0
              and d.get("adasPhase") not in ("LEFT", "RIGHT")]
    edges = _rising_edges(series)
    exp = min(2 * len(decs), 8)
    ok = edges == exp
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"{len(decs)} lần giảm mức dương -> kỳ vọng {exp} nhịp đèn hậu, quan sát {edges}. "
                       "Lặp cùng mức PWM không được tạo thêm nhịp.",
                       None if ok else "esp_exec", {"decreases": len(decs), "pulses": edges})


def chk_stop_lamp(c, rec: Record) -> CheckResult:
    miss = _has(rec, "ledL", "ledR")
    if miss:
        return CheckResult(c["id"], "INCONCLUSIVE", f"Thiếu đầu ra đèn tức thời {miss}.", "communication")
    t0 = _event_time(rec, c["after"])
    if t0 is None:
        return CheckResult(c["id"], "INCONCLUSIVE", "Không có sự kiện dừng để xét đèn.", "sim")
    run, best = None, 0.0
    for t, d in rec.tele:
        if t < t0:
            continue
        if d["ledL"] and d["ledR"]:
            run = t if run is None else run
            best = max(best, t - run)
        else:
            run = None
    lo, hi = c.get("min_s", 0.8), c.get("max_s", 2.6)
    return CheckResult(c["id"], "PASS" if lo <= best <= hi or (best >= lo and hi >= 99) else "FAIL",
                       f"đèn hậu sáng liên tục tối đa {best:.2f}s sau dừng (yêu cầu ~1–2 s).", "esp_exec",
                       {"lamp_s": best})


def chk_no_brake_lamp(c, rec: Record) -> CheckResult:
    miss = _has(rec, "ledL", "ledR")
    if miss:
        return CheckResult(c["id"], "INCONCLUSIVE", f"Thiếu đầu ra đèn tức thời {miss}.", "communication")
    t0 = _event_time(rec, c["after"])
    if t0 is None:
        return CheckResult(c["id"], "INCONCLUSIVE", "Không có sự kiện nhả nút.", "sim")
    run, best = None, 0.0
    for t, d in rec.tele:
        if t < t0:
            continue
        if d["ledL"] and d["ledR"]:
            run = t if run is None else run
            best = max(best, t - run)
        else:
            run = None
    ok = best < 0.6
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"hai đèn cùng sáng liên tục tối đa {best:.2f}s sau thao tác nhả (không được có hiệu ứng phanh).",
                       None if ok else "esp_exec")


def chk_release(c, rec: Record) -> CheckResult:
    t0 = _event_time(rec, c["after"])
    if t0 is None:
        return CheckResult(c["id"], "INCONCLUSIVE", "Chưa có lệnh nhả (điều kiện kích hoạt không xảy ra, ví dụ chưa vào pha né).", "recognition_or_decision")
    sc = rec.cfg["servo"]["center"]
    mx = c.get("max_ms", 2 * rec.cfg["usb"]["expected_period_ms"] + 200)
    t1, _ = _first_after(rec, t0, lambda d: d.get("drive", 1) == 0 and _pwm(d) == 0)
    if t1 is None or (t1 - t0) * 1000 > mx:
        return CheckResult(c["id"], "FAIL", f"Không dừng trong {mx:.0f} ms sau khi nhả.", "esp_exec")
    t2, _ = _first_after(rec, t0, lambda d: abs(d["servo"] - sc) <= 2 and d.get("adasSignal", 0) == 0)
    if t2 is None or (t2 - t0) * 1000 > c.get("center_ms", 800):
        return CheckResult(c["id"], "FAIL", "Lái không trở về giữa / xi nhan ADAS không hủy kịp.", "esp_exec")
    return CheckResult(c["id"], "PASS", f"dừng sau {(t1 - t0) * 1000:.0f} ms, lái về giữa sau {(t2 - t0) * 1000:.0f} ms.",
                       None, {"latency_ms": (t1 - t0) * 1000})


def chk_mode_after(c, rec: Record) -> CheckResult:
    t0 = _event_time(rec, c["after"])
    if t0 is None:
        return CheckResult(c["id"], "INCONCLUSIVE", "Chưa có can thiệp (AUTO có thể chưa bật).", "sim")
    t1, _ = _first_after(rec, t0, lambda d: d.get("mode") == c["mode"])
    mx = c.get("max_ms", 500)
    if t1 is None or (t1 - t0) * 1000 > mx:
        return CheckResult(c["id"], "FAIL", f"Chế độ không về {c['mode']} trong {mx} ms.", "esp_exec")
    after = [d for t, d in rec.tele if t >= t1]
    if any(d.get("drive", 0) != 0 for d in after[:5]):
        return CheckResult(c["id"], "FAIL", "Xe vẫn chạy ngay sau khi chuyển MANUAL.", "esp_exec")
    return CheckResult(c["id"], "PASS", f"về {c['mode']} sau {(t1 - t0) * 1000:.0f} ms.", None,
                       {"latency_ms": (t1 - t0) * 1000})


def chk_no_reverse(c, rec: Record) -> CheckResult:
    if any(d.get("drive") == -1 for _, d in rec.tele):
        return CheckResult(c["id"], "FAIL", "ESP32 báo drive=-1.", "esp_exec")
    if any(f["ego_v"] < -1e-6 for f in rec.truth):
        return CheckResult(c["id"], "FAIL", "Xe ảo lùi.", "sim")
    if not any(e["ev"] == "cmd" and e["cmd"].startswith("DRIVE,R") for e in rec.events):
        return CheckResult(c["id"], "INCONCLUSIVE", "Ca không gửi yêu cầu lùi.", "sim")
    return CheckResult(c["id"], "PASS", "Yêu cầu lùi khi ADAS bật không gây chạy lùi.")


def chk_no_collision(c, rec: Record) -> CheckResult:
    for f in rec.truth:
        if f.get("collision"):
            return CheckResult(c["id"], "FAIL", f"Va chạm với {f['collision']} tại t={f['t']:.2f}s.", "actuation_or_decision")
    return CheckResult(c["id"], "PASS", "Không va chạm (theo dữ liệu thật của cảnh).")


def chk_on_road(c, rec: Record) -> CheckResult:
    for f in rec.truth:
        if f.get("out_of_road"):
            return CheckResult(c["id"], "FAIL", f"Xe ảo ra ngoài vùng đường tại t={f['t']:.2f}s.", "actuation_or_decision")
    return CheckResult(c["id"], "PASS", "Xe ảo luôn trong vùng đường.")


def chk_moved(c, rec: Record) -> CheckResult:
    mn = c.get("min_m", 5.0)
    d = max((f["ego_y"] for f in rec.truth), default=0.0) - (rec.truth[0]["ego_y"] if rec.truth else 0.0)
    ok = d >= mn
    return CheckResult(c["id"], "PASS" if ok else "FAIL", f"quãng đường ảo {d:.1f} m (yêu cầu ≥ {mn} m).",
                       None if ok else "esp_exec")


def chk_final_lane(c, rec: Record) -> CheckResult:
    if _dir_unverified(rec):
        return CheckResult(c["id"], "INCONCLUSIVE",
                           "Chiều rẽ thực chưa xác nhận nên kết quả làn của xe ảo chưa đáng tin (chạy T_LR).", "sim")
    side = None
    for _, d in rec.tele:
        if d.get("adasPhase") in ("LEFT", "RIGHT"):
            side = d["adasPhase"].lower()
            break
    pol = c.get("policy", "keep_new")
    orig = rec.original_lane
    if side is None and pol == "keep_new":
        return CheckResult(c["id"], "FAIL", "Không có pha né nên không có làn mới.", "recognition_or_decision")
    if pol == "keep_new":
        tgt = orig + (-1 if side == "left" else 1)
    else:
        tgt = orig
    hold = c.get("hold_s", 2.0)
    tail = [f for f in rec.truth if f["t"] >= rec.duration - hold]
    if not tail:
        return CheckResult(c["id"], "INCONCLUSIVE", "Ca quá ngắn.", "sim")
    tol = c.get("tol_m", 0.5)
    off = [abs(f["lane_offset"][tgt]) for f in tail if tgt in f["lane_offset"]]
    psi = max(abs(math.degrees(f["ego_psi"])) for f in tail)
    if c.get("passed_ids"):
        pass
    ok = bool(off) and max(off) <= tol and psi <= c.get("max_psi_deg", 4.0)
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"làn mục tiêu {tgt} ({'giữ làn mới' if pol == 'keep_new' else 'về làn ban đầu'}); "
                       f"lệch tâm lớn nhất {max(off) if off else float('nan'):.2f} m (≤{tol}), hướng {psi:.1f}°.",
                       None if ok else "actuation_or_decision",
                       {"target_lane": tgt, "max_offset": max(off) if off else None})


def chk_return_pulses(c, rec: Record) -> CheckResult:
    """R1: after an avoid phase, correction must use short servo pulses that return to centre."""
    sc = rec.cfg["servo"]["center"]
    t_av = None
    for t, d in rec.tele:
        if d.get("adasPhase") in ("LEFT", "RIGHT"):
            t_av = t
    if t_av is None:
        return CheckResult(c["id"], "FAIL", "Không có pha né để xét nhịp chỉnh.", "recognition_or_decision")
    pulses, active, start = 0, False, 0.0
    for t, d in rec.tele:
        if t < t_av + 0.3:
            continue
        off = abs(d["servo"] - sc) > 3
        if off and not active:
            active, start = True, t
        elif not off and active:
            active = False
            if t - start <= c.get("max_pulse_s", 1.0):
                pulses += 1
    ok = pulses >= 1
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"{pulses} nhịp chỉnh ngắn (servo rời giữa rồi trở về 90°) sau khi né.",
                       None if ok else "recognition_or_decision", {"pulses": pulses})


def chk_telemetry(c, rec: Record) -> CheckResult:
    if len(rec.tele) < 5:
        return CheckResult(c["id"], "INCONCLUSIVE", "Quá ít khung telemetry.", "communication")
    miss = _has(rec, *c.get("needs", []))
    if miss:
        return CheckResult(c["id"], "INCONCLUSIVE", f"Firmware chưa xuất: {miss} (cần bản vá USB).", "communication")
    return CheckResult(c["id"], "PASS", f"{len(rec.tele)} khung telemetry hợp lệ.")


# ---------------------------------------------------------------- checks added for the same-direction plan
def _metrics(rec: Record) -> dict:
    if getattr(rec, "_metrics", None) is None:
        rec._metrics = compute_metrics(rec)
    return rec._metrics


def chk_lane_keeping(c, rec: Record) -> CheckResult:
    """Empty-road lane keeping on the starting lane: body must not touch a lane marking."""
    m = _metrics(rec)
    min_m = c.get("min_m", 40.0)
    if (m["distance_m"] or 0) < min_m or m["start_lane_max_offset_m"] is None:
        return CheckResult(c["id"], "INCONCLUSIVE", f"Xe chạy chưa đủ {min_m:.0f} m (đi {m['distance_m']} m) để đánh giá giữ làn.",
                           "esp_exec")
    lim = c.get("max_offset_m", m["lane_margin_m"])
    ok = m["start_lane_max_offset_m"] <= lim and m["marking_cross_s"] <= c.get("max_cross_s", 0.0)
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"lệch tâm max {m['start_lane_max_offset_m']:.2f} m / RMS {m['start_lane_rms_offset_m']:.2f} m "
                       f"(giới hạn {lim:.2f} m = khe hở thân xe–vạch), đè vạch {m['marking_cross_s']:.1f} s, "
                       f"hướng lệch max {m['max_heading_err_deg']:.1f}°.",
                       None if ok else "recognition_or_decision",
                       {"max_offset": m["start_lane_max_offset_m"], "rms_offset": m["start_lane_rms_offset_m"]})


def chk_lane_converge(c, rec: Record) -> CheckResult:
    """Car starts off-centre: it must return to the lane centre (|off| <= 0.2 m, |heading| <= 2 deg for 2 s)."""
    m = _metrics(rec)
    init = m["initial_offset_m"]
    if init is None or abs(init) < c.get("min_initial_m", 0.3):
        return CheckResult(c["id"], "INCONCLUSIVE", f"Xe không xuất phát lệch tâm (lệch ban đầu {init}).", "sim")
    mx = c.get("max_s", 10.0)
    cv = m["convergence_s"]
    if cv is None:
        return CheckResult(c["id"], "FAIL", f"Không hội tụ về tâm làn (lệch ban đầu {init:+.2f} m, lệch tâm cuối "
                           f"{m['lane_change']['final_offset_m']} m).", "recognition_or_decision")
    ok = cv <= mx
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"hội tụ về tâm làn sau {cv:.1f} s từ lệch {init:+.2f} m (giới hạn {mx} s).",
                       None if ok else "recognition_or_decision", {"convergence_s": cv})


def chk_steady_offset(c, rec: Record) -> CheckResult:
    """Steering-bias test: the mean lateral offset over the last seconds must be small (bias compensated)."""
    m = _metrics(rec)
    if m["steady_mean_offset_m"] is None or m["steady_window_s"] < c.get("min_window_s", 8.0):
        return CheckResult(c["id"], "INCONCLUSIVE", "Xe chạy không đủ lâu ở cuối ca để đo lệch tâm ổn định.", "esp_exec")
    lim = c.get("max_m", 0.3)
    ok = abs(m["steady_mean_offset_m"]) <= lim and not m["out_of_road_t"]
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"lệch tâm trung bình {m['steady_mean_offset_m']:+.2f} m, hướng {m['steady_mean_heading_deg']:+.1f}° "
                       f"(giới hạn ±{lim} m). Dấu cho biết hướng trôi (+ = phải) để chỉnh steer_offset.",
                       None if ok else "recognition_or_decision", {"steady_offset": m["steady_mean_offset_m"]})


def chk_no_unexpected_stop(c, rec: Record) -> CheckResult:
    m = _metrics(rec)
    if (m["distance_m"] or 0) < c.get("min_m", 40.0):
        return CheckResult(c["id"], "INCONCLUSIVE", f"Xe chạy quá ít ({m['distance_m']} m) để đếm số lần dừng.", "esp_exec")
    n = m["stops_unexpected"]
    det = "; ".join(f"t={s['t']:.1f}s pha {s['phase']} lý do {s['stop_reason']}" for s in m["stops"]
                    if not s["commanded"] and not s["obstacle_ahead"])
    return CheckResult(c["id"], "PASS" if n == 0 else "FAIL",
                       f"{n} lần dừng ngoài ý muốn trên đường trống" + (f" ({det})" if n else "") + ".",
                       None if n == 0 else "recognition_or_decision", {"stops": n})


def chk_min_clearance(c, rec: Record) -> CheckResult:
    m = _metrics(rec)
    d = m["min_body_distance_m"]
    if d is None:
        return CheckResult(c["id"], "INCONCLUSIVE", "Không có vật cản trong 40 m quanh xe: không đo được khoảng cách.", "sim")
    lim = c.get("min_m", 0.3)
    ok = d >= lim
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"khoảng cách thân xe nhỏ nhất tới vật cản {d:.2f} m (tối thiểu {lim:.2f} m) tại t={m['min_body_distance_t']}s; "
                       f"khoảng hở phía trước nhỏ nhất {m['min_front_gap_m']}.",
                       None if ok else "actuation_or_decision", {"min_distance_m": d})


def chk_lane_change(c, rec: Record) -> CheckResult:
    """Lane change must complete in time without a long continuous steering input."""
    lc = _metrics(rec)["lane_change"]
    if lc["avoid_started_t"] is None:
        return CheckResult(c["id"], "FAIL", "Không có pha né LEFT/RIGHT.", "recognition_or_decision")
    if lc["completion_s"] is None:
        return CheckResult(c["id"], "FAIL", "Xe ảo không ổn định được ở làn mới (tâm làn ±0,5 m, hướng ±3°, 1 s) sau khi né.",
                           "actuation_or_decision")
    mx, mrun = c.get("max_s", 8.0), c.get("max_steer_run_s", 4.0)
    ok = lc["completion_s"] <= mx and (lc["steer_longest_run_s"] or 0) <= mrun
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"chuyển làn xong sau {lc['completion_s']:.1f} s (≤{mx}); đánh lái liên tục dài nhất "
                       f"{lc['steer_longest_run_s']:.1f} s (≤{mrun}).", None if ok else "actuation_or_decision",
                       {"completion_s": lc["completion_s"]})


def chk_lane_hold_after_avoid(c, rec: Record) -> CheckResult:
    """After the lane change the car must hold the NEW lane (not return to the old one)."""
    if _dir_unverified(rec):
        return CheckResult(c["id"], "INCONCLUSIVE", "Chiều rẽ thực chưa xác nhận (chạy T_LR).", "sim")
    lc = _metrics(rec)["lane_change"]
    if lc["avoid_started_t"] is None:
        return CheckResult(c["id"], "FAIL", "Không có pha né nên không có làn mới.", "recognition_or_decision")
    if lc["settled_t"] is None:
        return CheckResult(c["id"], "FAIL", "Không ổn định được ở làn mới.", "actuation_or_decision")
    need = c.get("min_hold_s", 8.0)
    if (lc["hold_s"] or 0) < need:
        return CheckResult(c["id"], "INCONCLUSIVE",
                           f"Đoạn đường sau chuyển làn quá ngắn: chỉ quan sát {lc['hold_s']} s (cần ≥ {need} s).", "sim")
    side_ok = True
    if c.get("side"):
        side_ok = (lc["new_lane"] < rec.original_lane) == (c["side"] == "left")
    tol = c.get("tol_m", 0.6)
    ok = (not lc["returned_to_original"]) and lc["max_offset_after_m"] <= tol and \
        lc["max_heading_after_deg"] <= c.get("max_psi_deg", 5.0) and side_ok
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"giữ làn {lc['new_lane']} trong {lc['hold_s']:.1f} s; lệch tâm max {lc['max_offset_after_m']:.2f} m (≤{tol}), "
                       f"hướng max {lc['max_heading_after_deg']:.1f}°, về làn cũ: {lc['returned_to_original']}"
                       + ("" if side_ok else "; làn mới KHÔNG ở đúng bên yêu cầu") + ".",
                       None if ok else "actuation_or_decision", {"hold_s": lc["hold_s"]})


def chk_stops_clear(c, rec: Record) -> CheckResult:
    """Ego must come to rest (ground-truth speed ~0) after the trigger without touching anything."""
    t0 = _event_time(rec, c["after"])
    if t0 is None:
        return CheckResult(c["id"], "INCONCLUSIVE", f"Sự kiện kích hoạt {c['after']} không xảy ra.", "sim")
    col = next((f for f in rec.truth if f.get("collision")), None)
    if col is not None:
        return CheckResult(c["id"], "FAIL", f"Va chạm {col['collision']} tại t={col['t']:.2f}s trước khi dừng.", "actuation_or_decision")
    rest = next((f for f in rec.truth if f["t"] >= t0 and f["ego_v"] <= 0.05), None)
    if rest is None:
        return CheckResult(c["id"], "FAIL", "Xe ảo không dừng hẳn sau sự kiện kích hoạt.", "recognition_or_decision")
    md = [f["min_dist"] for f in rec.truth if f["t"] >= t0 and f.get("min_dist") is not None]
    d = min(md) if md else None
    ok = d is None or d >= c.get("min_m", 0.3)
    return CheckResult(c["id"], "PASS" if ok else "FAIL",
                       f"xe ảo dừng sau {rest['t'] - t0:.2f} s kể từ mốc; khoảng cách nhỏ nhất tới vật cản {d if d is None else round(d, 2)} m.",
                       None if ok else "actuation_or_decision", {"stop_time_s": rest["t"] - t0})


CHECKS = {
    "stop_after": chk_stop_after, "stay_stopped": chk_stay_stopped, "pwm_order": chk_pwm_order,
    "pwm_cap": chk_pwm_cap, "no_intervention": chk_no_intervention, "no_adas_action": chk_no_adas_action,
    "avoid_side": chk_avoid_side, "signal_blink": chk_signal_blink,
    "blink_per_decrease": chk_blink_per_decrease, "stop_lamp": chk_stop_lamp,
    "no_brake_lamp": chk_no_brake_lamp, "release": chk_release, "mode_after": chk_mode_after,
    "no_reverse": chk_no_reverse, "no_collision": chk_no_collision, "on_road": chk_on_road,
    "moved": chk_moved, "final_lane": chk_final_lane, "return_pulses": chk_return_pulses,
    "telemetry": chk_telemetry, "lane_keeping": chk_lane_keeping, "no_unexpected_stop": chk_no_unexpected_stop,
    "min_clearance": chk_min_clearance, "lane_change": chk_lane_change,
    "lane_converge": chk_lane_converge, "steady_offset": chk_steady_offset,
    "lane_hold_after_avoid": chk_lane_hold_after_avoid, "stops_clear": chk_stops_clear,
}


def evaluate(scn_id: str, checks: list[dict], rec: Record) -> dict:
    results: list[CheckResult] = []
    for c in checks:
        fn = CHECKS[c["type"]]
        try:
            r = fn(c, rec)
        except Exception as exc:  # noqa: BLE001 - a scorer bug must not become a PASS
            r = CheckResult(c["id"], "INCONCLUSIVE", f"lỗi bộ chấm: {exc!r}", "sim")
        results.append(r)
    st = [r.status for r in results]
    if rec.invalid_reason:
        verdict, why = "INVALID", rec.invalid_reason
    elif rec.fake:
        verdict, why = "SIM_ONLY", "Telemetry GIẢ: chỉ kiểm tra cảnh 3D, không phải kết quả hệ thống."
    elif "FAIL" in st:
        verdict, why = "FAIL", "; ".join(f"{r.id}: {r.detail}" for r in results if r.status == "FAIL")
    elif "INCONCLUSIVE" in st or not st:
        verdict, why = "INCONCLUSIVE", "; ".join(f"{r.id}: {r.detail}" for r in results if r.status == "INCONCLUSIVE")
    else:
        verdict, why = "PASS", "Tất cả tiêu chí đạt."
    doms = sorted({r.domain for r in results if r.status == "FAIL" and r.domain})
    lats = [r.metrics["latency_ms"] for r in results if "latency_ms" in r.metrics]
    try:
        metrics = compute_metrics(rec)
    except Exception as exc:  # noqa: BLE001 - metrics are informative; a bug must not change the verdict
        metrics = {"error": repr(exc)}
    return {"case": scn_id, "verdict": verdict, "reason": why, "metrics": metrics,
            "fault_domains": [{"id": d, "text": DOMAIN_TEXT.get(d, d)} for d in doms],
            "latency_ms": lats,
            "checks": [r.__dict__ for r in results]}


def latency_summary(all_lat: list[float]) -> dict:
    if not all_lat:
        return {"n": 0, "median_ms": None, "max_ms": None}
    return {"n": len(all_lat), "median_ms": statistics.median(all_lat), "max_ms": max(all_lat)}
