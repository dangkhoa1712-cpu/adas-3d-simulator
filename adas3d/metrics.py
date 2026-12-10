"""Per-run measurements computed from the recorded ESP32 telemetry and the simulation ground truth.

The ground truth (lane, distances, collisions) is used ONLY here and in scoring. It is never sent to
the Pi, which only sees camera images. All times are seconds on the laptop monotonic clock, relative
to run start. Distances are simulation data (not measurements made by the Pi). Speed/PWM mapping and
vehicle dynamics are assumptions (see config.toml), so metrics that depend on them (stopping
distance, lane-change time) are only as good as that calibration.

compute_metrics() returns plain JSON-serialisable data; a missing quantity is None, never a guess.
"""
from __future__ import annotations

import math

SETTLE_S = 1.0            # a lane change counts as complete once centred+aligned for this long
SETTLE_OFFSET_M = 0.5     # |lateral offset to the new lane centre|
SETTLE_HEADING_DEG = 3.0  # |heading minus lane direction|
STEER_ACTIVE_DEG = 3.0    # servo deviation from centre that counts as "steering"
COMMANDED_STOP_WINDOW_S = 1.5
CONVERGE_OFFSET_M = 0.2   # "back on the lane centre": |offset| and heading within these for CONVERGE_HOLD_S
CONVERGE_HEADING_DEG = 2.0
CONVERGE_HOLD_S = 2.0
STEADY_WINDOW_S = 10.0    # last seconds used for the steady-state offset/heading (steering-offset test)
OBSTACLE_NEAR_M = 35.0


def _dt(frames, i):
    if i + 1 < len(frames):
        return min(max(frames[i + 1]["t"] - frames[i]["t"], 0.0), 0.2)
    return 0.0


def _runs(series, pred):
    """series [(t, value)] -> list of (t_start, t_end) where pred(value) holds."""
    out, start, last = [], None, None
    for t, v in series:
        if pred(v):
            if start is None:
                start = t
            last = t
        elif start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, last))
    return out


def compute_metrics(rec) -> dict:
    cfg = rec.cfg or {}
    truth = list(rec.truth)
    tele = list(rec.tele)
    events = list(rec.events)
    lw = float(cfg.get("road", {}).get("lane_width_m", 3.5))
    cw = float(cfg.get("vehicle", {}).get("width_m", 1.8))
    margin = max((lw - cw) / 2.0, 0.0)          # lateral slack before the body touches a lane marking
    sc = cfg.get("servo", {}).get("center", 90)
    orig = rec.original_lane
    m: dict = {"lane_margin_m": round(margin, 3), "truth_frames": len(truth), "tele_frames": len(tele)}

    # ---- outcome -----------------------------------------------------------
    col = next(({"id": f["collision"], "t": round(f["t"], 3)} for f in truth if f.get("collision")), None)
    out = next((round(f["t"], 3) for f in truth if f.get("out_of_road")), None)
    m["collision"] = col
    m["out_of_road_t"] = out
    m["success_basis"] = "no collision and stayed on the road" if (col is None and out is None) else "collision or left the road"

    # ---- distance to obstacles ---------------------------------------------
    md = [(f["min_dist"], f["t"]) for f in truth if f.get("min_dist") is not None]
    mg = [(f["front_gap"], f["t"], f.get("front_id")) for f in truth if f.get("front_gap") is not None]
    m["min_body_distance_m"] = round(min(md)[0], 3) if md else None
    m["min_body_distance_t"] = round(min(md)[1], 3) if md else None
    m["min_front_gap_m"] = round(min(mg, key=lambda x: x[0])[0], 3) if mg else None
    m["min_front_gap_id"] = min(mg, key=lambda x: x[0])[2] if mg else None

    # ---- motion ------------------------------------------------------------
    moving = [f for f in truth if f["ego_v"] > 0.3]
    m["distance_m"] = round(truth[-1]["ego_y"] - truth[0]["ego_y"], 2) if truth else None
    m["max_speed_mps"] = round(max((f["ego_v"] for f in truth), default=0.0), 3)
    m["final_speed_mps"] = round(truth[-1]["ego_v"], 3) if truth else None

    # ---- lane keeping on the starting lane -----------------------------------
    offs = [abs(f["lane_offset"][orig]) for f in moving if orig in f["lane_offset"]]
    if offs:
        m["start_lane_max_offset_m"] = round(max(offs), 3)
        m["start_lane_rms_offset_m"] = round(math.sqrt(sum(o * o for o in offs) / len(offs)), 3)
    else:
        m["start_lane_max_offset_m"] = m["start_lane_rms_offset_m"] = None
    herr = [abs(math.degrees(f.get("heading_err", 0.0))) for f in moving]
    m["max_heading_err_deg"] = round(max(herr), 2) if herr else None
    # start-lane convergence (cases that start off-centre) and steady-state bias (signed, + = right)
    sig = [(f["t"], f["lane_offset"][orig], math.degrees(f.get("heading_err", 0.0)))
           for f in truth if orig in f["lane_offset"]]
    m["initial_offset_m"] = round(sig[0][1], 3) if sig else None
    conv, cs = None, None
    for t, o, h in sig:
        if abs(o) <= CONVERGE_OFFSET_M and abs(h) <= CONVERGE_HEADING_DEG:
            cs = t if cs is None else cs
            if t - cs >= CONVERGE_HOLD_S:
                conv = cs
                break
        else:
            cs = None
    m["convergence_s"] = None if conv is None else round(conv, 2)
    tail = [(o, h) for t, o, h in sig if truth and t >= truth[-1]["t"] - STEADY_WINDOW_S]
    mv = [f for f in truth if truth and f["t"] >= truth[-1]["t"] - STEADY_WINDOW_S and f["ego_v"] > 0.3]
    m["steady_window_s"] = round(mv[-1]["t"] - mv[0]["t"], 1) if mv else 0.0
    if mv and len(tail) > 5:
        m["steady_mean_offset_m"] = round(sum(o for o, _ in tail) / len(tail), 3)
        m["steady_mean_heading_deg"] = round(sum(h for _, h in tail) / len(tail), 2)
    else:
        m["steady_mean_offset_m"] = m["steady_mean_heading_deg"] = None
    cross = 0.0
    for i, f in enumerate(truth):
        if f["ego_v"] > 0.3 and abs(f["lane_offset"].get(f["lane"], 0.0)) > margin:
            cross += _dt(truth, i)
    m["marking_cross_s"] = round(cross, 2)

    # ---- avoidance / lane change ---------------------------------------------
    t_av, side = None, None
    for t, d in tele:
        if d.get("adasPhase") in ("LEFT", "RIGHT"):
            t_av, side = t, d["adasPhase"].lower()
            break
    lc = {"avoid_started_t": None if t_av is None else round(t_av, 3), "avoid_side": side,
          "new_lane": None, "completion_s": None, "settled_t": None, "hold_s": None,
          "max_offset_after_m": None, "max_heading_after_deg": None, "returned_to_original": None,
          "final_lane": truth[-1]["lane"] if truth else None, "final_offset_m": None, "final_heading_deg": None,
          "steer_active_total_s": None, "steer_longest_run_s": None}
    if truth:
        fl = truth[-1]
        lc["final_offset_m"] = round(fl["lane_offset"].get(fl["lane"], 0.0), 3)
        lc["final_heading_deg"] = round(math.degrees(fl.get("heading_err", 0.0)), 2)
    if t_av is not None:
        cand_start, new_lane, settled = None, None, None
        for f in truth:
            if f["t"] < t_av:
                continue
            ok_lane = None
            for k, o in f["lane_offset"].items():
                if k != orig and abs(o) <= SETTLE_OFFSET_M and abs(math.degrees(f.get("heading_err", 0.0))) <= SETTLE_HEADING_DEG:
                    ok_lane = k
            if ok_lane is not None and (new_lane is None or ok_lane == new_lane):
                if cand_start is None:
                    cand_start, new_lane = f["t"], ok_lane
                if f["t"] - cand_start >= SETTLE_S:
                    settled = cand_start
                    break
            else:
                cand_start, new_lane = None, None
        if settled is not None:
            lc.update(new_lane=new_lane, settled_t=round(settled, 3), completion_s=round(settled - t_av, 3))
            lc["hold_s"] = round(truth[-1]["t"] - settled, 2)
            after = [f for f in truth if f["t"] >= settled + SETTLE_S] or [f for f in truth if f["t"] >= settled]
            lc["max_offset_after_m"] = round(max(abs(f["lane_offset"][new_lane]) for f in after), 3)
            lc["max_heading_after_deg"] = round(max(abs(math.degrees(f.get("heading_err", 0.0))) for f in after), 2)
            lc["returned_to_original"] = any(f["lane"] == orig and abs(f["lane_offset"][orig]) <= SETTLE_OFFSET_M
                                             for f in after)
        runs = _runs([(t, abs(d.get("servo", sc) - sc)) for t, d in tele if t >= t_av],
                     lambda v: v > STEER_ACTIVE_DEG)
        if runs:
            lc["steer_active_total_s"] = round(sum(b - a for a, b in runs), 2)
            lc["steer_longest_run_s"] = round(max(b - a for a, b in runs), 2)
        else:
            lc["steer_active_total_s"] = lc["steer_longest_run_s"] = 0.0
    m["lane_change"] = lc

    # ---- stops --------------------------------------------------------------
    cmd_t = [e["t"] for e in events if e.get("ev") == "cmd" and str(e.get("cmd", "")).startswith(("DRIVE,S", "STOP"))]
    cmd_t += [e["t"] for e in events if e.get("ev") == "step" and e.get("name") in ("pause_keep", "ws_drop")]
    stops, was = [], False
    for t, d in tele:
        mv = d.get("drive", 0) != 0 and int(d.get("pwmPct", d.get("speed", 0)) or 0) > 0
        if was and not mv:
            gap = None
            if truth:
                gap = min(truth, key=lambda f: abs(f["t"] - t)).get("front_gap")
            commanded = any(0.0 <= t - c <= COMMANDED_STOP_WINDOW_S for c in cmd_t)
            stops.append({"t": round(t, 3), "phase": d.get("adasPhase"), "stop_reason": d.get("stopReason"),
                          "front_gap_m": None if gap is None else round(gap, 2), "commanded": commanded,
                          "obstacle_ahead": gap is not None and gap <= OBSTACLE_NEAR_M})
        was = mv
    m["stops"] = stops
    m["stops_unexpected"] = sum(1 for s in stops if not s["commanded"] and not s["obstacle_ahead"])
    m["stops_total"] = len(stops)

    # ---- ESP state transitions (to compare against the Pi log) -----------------
    trans, prev = [], {}
    fields = ("mode", "adasPhase", "adasSignal", "demoStopLatched", "drive", "pwmPct", "stopReason")
    for t, d in tele:
        for k in fields:
            if k in d and k in prev and d[k] != prev[k]:
                trans.append({"t": round(t, 3), "field": k, "from": prev[k], "to": d[k]})
            if k in d:
                prev[k] = d[k]
    m["esp_transitions"] = trans[:400]
    m["esp_transitions_truncated"] = len(trans) > 400
    m["esp_final"] = {k: prev.get(k) for k in fields}

    # ---- stop-latency marks T0..T3 ---------------------------------------------
    m["latency_marks"] = latency_marks(rec)
    m["collision_event_t"] = next((e["t"] for e in events if e.get("ev") == "COLLISION"), None)

    # ---- link health / events -----------------------------------------------
    st = [e for e in events if e.get("ev") == "stale"]
    m["stale_events"] = len(st)
    m["stale_max_age_ms"] = max((e.get("age_ms", 0) for e in st), default=None)
    ve = [e for e in events if e.get("ev") == "vision"]
    m["vision_events"] = [{"t": round(e["t"], 3), "mode": e.get("mode")} for e in ve]
    we = [e for e in events if e.get("ev") == "world"]
    m["world_events"] = [{"t": round(e["t"], 3), "name": e.get("name"), "id": e.get("id")} for e in we]
    return m


def _applied_pwm(d: dict):
    """pwmApplied as the ESP reports it (raw 0..255 on V4, percent on V2+patch); None if absent."""
    for k in ("pwmApplied", "pwmDuty", "pwmPct"):
        if d.get(k) is not None:
            return d[k]
    return None


def latency_marks(rec) -> dict:
    """Four stamps for measuring stop latency (laptop monotonic clock, seconds since run start):
      T0  ground-truth gap to the vehicle ahead first below [latency].danger_gap_m  (simulation knows it)
      T1  first telemetry with adasPhase == STOP at/after T0
      T2  first telemetry with pwmApplied == 0 after the car was moving, at/after T1 (else T0 / motion start)
      T3  first simulated-car frame with speed == 0 at/after T2
    plus ESP seq/ms of the packets behind T1 and T2 (and the latest packet when T3 happened), so the
    ESP clock can be matched against the Pi log. A stamp that never happened is None."""
    thr = float(rec.cfg.get("latency", {}).get("danger_gap_m", 20.0))
    truth, tele = rec.truth, rec.tele
    t0 = next((f["t"] for f in truth if f.get("front_gap") is not None and f["front_gap"] < thr), None)
    moving_t = next((t for t, d in tele if d.get("drive", 0) != 0 and (_applied_pwm(d) or 0) > 0), None)
    t1 = f1 = None
    for t, d in tele:
        if d.get("adasPhase") == "STOP" and (t0 is None or t >= t0) and moving_t is not None and t >= moving_t:
            t1, f1 = t, d
            break
    anchor = t1 if t1 is not None else (t0 if t0 is not None else moving_t)
    t2 = f2 = None
    if anchor is not None and moving_t is not None:
        for t, d in tele:
            if t >= max(anchor, moving_t) and t > moving_t and _applied_pwm(d) == 0:
                t2, f2 = t, d
                break
    t3 = None
    if t2 is not None:
        t3 = next((f["t"] for f in truth if f["t"] >= t2 and abs(f["ego_v"]) <= 1e-9), None)
    f3 = None
    if t3 is not None:
        prior = [d for t, d in tele if t <= t3]
        f3 = prior[-1] if prior else None

    def esp(d):
        return None if d is None else {"seq": d.get("seq"), "ms": d.get("ms"), "adasPhase": d.get("adasPhase"),
                                       "pwmApplied": _applied_pwm(d), "drive": d.get("drive")}

    def r(x):
        return None if x is None else round(x, 3)

    def dlt(a, b):
        return None if a is None or b is None else round(b - a, 3)
    return {"danger_gap_m": thr, "T0_gap_below_threshold": r(t0), "T1_adasPhase_STOP": r(t1),
            "T2_pwmApplied_0": r(t2), "T3_sim_speed_0": r(t3),
            "T1_minus_T0_s": dlt(t0, t1), "T2_minus_T1_s": dlt(t1, t2), "T3_minus_T2_s": dlt(t2, t3),
            "T3_minus_T0_s": dlt(t0, t3),
            "esp_T1": esp(f1), "esp_T2": esp(f2), "esp_at_T3": esp(f3),
            "note": "ESP seq/ms identify the packets; laptop time is quantised by the ~100 ms USB period."}


def format_table(m: dict) -> list[tuple[str, str]]:
    """(indicator, value) rows for the monitor log / report. Values say 'n/a' when unmeasured."""
    def f(v, fmt="{}", unit=""):
        return "n/a" if v is None else fmt.format(v) + unit
    lc = m.get("lane_change", {})
    rows = [
        ("Va chạm", "KHÔNG" if not m.get("collision") else f"{m['collision']['id']} @ {m['collision']['t']}s"),
        ("Ra khỏi mặt đường", "KHÔNG" if m.get("out_of_road_t") is None else f"@ {m['out_of_road_t']}s"),
        ("Khoảng cách thân xe nhỏ nhất tới vật cản", f(m.get("min_body_distance_m"), "{:.2f}", " m")),
        ("Khoảng hở phía trước nhỏ nhất", f(m.get("min_front_gap_m"), "{:.2f}", " m")),
        ("Lệch tâm làn xuất phát (max / RMS)",
         f"{f(m.get('start_lane_max_offset_m'), '{:.2f}')} / {f(m.get('start_lane_rms_offset_m'), '{:.2f}')} m"),
        ("Hướng xe so với làn (max)", f(m.get("max_heading_err_deg"), "{:.1f}", "°")),
        ("Lệch ban đầu / thời gian hội tụ về tâm làn",
         f"{f(m.get('initial_offset_m'), '{:+.2f}', ' m')} / {f(m.get('convergence_s'), '{:.1f}', ' s')}"),
        ("Lệch tâm / hướng trung bình 10 s cuối (có dấu, + = phải)",
         f"{f(m.get('steady_mean_offset_m'), '{:+.2f}', ' m')} / {f(m.get('steady_mean_heading_deg'), '{:+.1f}', '°')}"),
        ("Thời gian đè vạch", f(m.get("marking_cross_s"), "{:.1f}", " s")),
        ("Bắt đầu né / làn mới", f"{f(lc.get('avoid_started_t'), '{:.1f}', 's')} / {f(lc.get('new_lane'))}"),
        ("Thời gian hoàn thành chuyển làn", f(lc.get("completion_s"), "{:.1f}", " s")),
        ("Đánh lái liên tục dài nhất", f(lc.get("steer_longest_run_s"), "{:.1f}", " s")),
        ("Sau né: lệch tâm max / hướng max",
         f"{f(lc.get('max_offset_after_m'), '{:.2f}')} m / {f(lc.get('max_heading_after_deg'), '{:.1f}')}°"),
        ("Tự trở về làn cũ", f(lc.get("returned_to_original"))),
        ("Số lần dừng (không do lệnh / có vật cản)",
         f"{m.get('stops_unexpected')} / {sum(1 for s in m.get('stops', []) if s['obstacle_ahead'])}"),
        ("Dữ liệu ESP cũ (số lần / tuổi max)", f"{m.get('stale_events')} / {f(m.get('stale_max_age_ms'), '{:.0f}', ' ms')}"),
        ("Số lần đổi trạng thái ESP", str(len(m.get("esp_transitions", [])))),
        ("T0/T1/T2/T3 (nguy hiểm/STOP/pwm=0/xe ảo v=0)",
         " / ".join("-" if m.get("latency_marks", {}).get(k) is None else f"{m['latency_marks'][k]:.2f}s"
                    for k in ("T0_gap_below_threshold", "T1_adasPhase_STOP", "T2_pwmApplied_0", "T3_sim_speed_0"))),
    ]
    return rows
