"""Virtual vehicle: kinematic bicycle model driven ONLY by applied ESP32 state.

No lane keeping, no obstacle avoidance, no pull-to-centre. Inputs:
  * propulsion: telemetry drive (0 forces zero input even if 'speed' keeps old value),
    PWM percent -> virtual m/s through the calibration table;
  * steering: applied servo angle (or firmware 'wheel' field) -> front wheel angle through
    a separate, calibratable mapping. Servo angle difference is NOT the wheel angle.

The Pi's *requested* PWM and the firmware `speed` field are never used: only what the ESP32 reports
as applied (`pwmApplied` -> `pwmPct`, `drive`, `servo`). Target speed = 0 when drive == 0 or
pwmApplied == 0, or when the telemetry has no applied-PWM field at all.

Near-zero inertia (tune the constants below, no logic change needed):
  * stop: the speed goes to 0 within BRAKE_TIME and snaps to exactly 0 below STOP_SNAP_SPEED, applied
    on the very first tick after a telemetry packet reports the stop (no smoothing of the stop state);
  * speed up: reaches the target in about ACCEL_TIME; step down (100 -> 93 -> 80): about SLOW_TIME;
  * only steering (slew-rate limit) and position (integration) are smoothed.
All values are for the MODEL-car scale and are assumptions until measured on the real car.

Coordinates (Panda3D): x right, y forward, heading psi in radians, positive = turning LEFT
(counter-clockwise seen from above). Forward vector = (-sin psi, cos psi).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .protocol import Telemetry

# ----------------------------------------------------------------- tunable motion parameters
MAX_SPEED_MS = 8.0        # virtual speed at PWM 100, m/s, for the 4.5 m virtual car (model-car scale; ASSUMED, unmeasured).
                          # [speed_table] only gives the RATIOS between PWM levels (100 -> 1.0).
ACCEL_TIME = 0.25         # s to go from 0 to MAX_SPEED_MS (smaller = snappier)
SLOW_TIME = 0.20          # s to go from MAX_SPEED_MS down to a lower non-zero level (100 -> 93 -> 80)
BRAKE_TIME = 0.10         # s to go from MAX_SPEED_MS to 0 when the target is 0 (STOP / key release / PWM 0)
STOP_SNAP_SPEED = 0.5     # m/s: when the target is 0 and |v| is below this, v is set to exactly 0


def pwm_to_speed(pwm: float, points: list[tuple[int, float]]) -> float:
    """Piecewise-linear interpolation of the PWM->m/s table (clamped)."""
    if pwm <= points[0][0]:
        return points[0][1]
    for (p0, v0), (p1, v1) in zip(points, points[1:]):
        if pwm <= p1:
            return v0 + (v1 - v0) * (pwm - p0) / (p1 - p0)
    return points[-1][1]


def servo_to_norm(servo: float, left: float, center: float, right: float) -> float:
    """Servo angle -> -1..+1 (negative = toward 'left' calibration end, positive = 'right' end)."""
    if servo >= center:
        n = (servo - center) / (right - center)
    else:
        n = (servo - center) / (center - left)
    return max(-1.0, min(1.0, n))


@dataclass
class VehicleState:
    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    v: float = 0.0                 # signed m/s
    delta: float = 0.0             # front wheel angle, rad, + = left
    steer_norm: float = 0.0        # -1..1 toward servo-left..servo-right end
    v_target: float = 0.0          # speed the ESP-reported PWM maps to (before inertia)
    sim_time: float = 0.0
    distance: float = 0.0


@dataclass
class VehicleModel:
    cfg: dict
    s: VehicleState = field(default_factory=VehicleState)

    def __post_init__(self):
        from .config import speed_points
        self.points = speed_points(self.cfg)
        v = self.cfg["vehicle"]
        self.L = float(v["wheelbase_m"])
        self.max_delta = math.radians(float(v["max_wheel_deg"]))
        sv = self.cfg["servo"]
        self.sl, self.sc, self.sr = sv["left"], sv["center"], sv["right"]
        # sign applied to normalised servo deflection to obtain +left wheel angle
        self.sign = 1.0 if sv["servo_high_turns"] == "left" else -1.0
        self.source = v["steer_source"]
        dyn = self.cfg.get("dynamics") or {}
        self.dyn_on = bool(dyn.get("enabled", False))
        self.bias = 0.0
        self.blocked = False      # latched by block(): collision, car stays put until reset()
        self.steer_rate = math.radians(float(dyn.get("steer_rate_deg_s", 90.0)))

    def reset(self, x: float, y: float = 0.0, psi: float = 0.0, steer_bias_deg: float = 0.0):
        """steer_bias_deg: scenario-defined systematic steering error (+ = left), added to the wheel angle
        (test of the controller's steering-offset compensation; the ESP/Pi are not told)."""
        self.s = VehicleState(x=x, y=y, psi=psi)
        self.blocked = False
        self.bias = math.radians(steer_bias_deg)

    def block(self, pose: tuple[float, float, float]):
        """Collision: put the car back at the last non-overlapping pose and hold it there (no tunnelling)."""
        self.s.x, self.s.y, self.s.psi = pose
        self.s.v = 0.0
        self.s.v_target = 0.0
        self.blocked = True

    # -- mapping --------------------------------------------------------
    def steering_from_telemetry(self, t: Telemetry) -> tuple[float, float]:
        """Return (steer_norm, delta_rad). steer_norm: -1..+1 servo-left..servo-right end."""
        if self.source == "wheel" and t.get("wheel") is not None:
            # firmware UI wheel: negative = left, positive = right, range -90..90
            w = max(-90.0, min(90.0, float(t.get("wheel"))))
            n_servo_like = w / 90.0
            delta = -n_servo_like * self.max_delta + self.bias
            return n_servo_like, delta
        n = servo_to_norm(float(t.get("servo")), self.sl, self.sc, self.sr)
        # n>0 means servo>center ('right' end). servo_high_turns tells which way the car turns.
        delta = self.sign * n * self.max_delta + self.bias
        return n, delta

    def propulsion_from_telemetry(self, t: Telemetry) -> float:
        """Signed virtual speed in m/s from the APPLIED PWM. drive == 0 or pwmApplied == 0 => exactly 0.
        The firmware `speed` field (retained user setting / Pi request) is deliberately ignored."""
        d = t.drive_input
        pwm = t.get("pwmPct")
        if d == 0 or pwm is None or float(pwm) <= 0:
            return 0.0
        full = pwm_to_speed(100.0, self.points) or 1.0
        return d * MAX_SPEED_MS * pwm_to_speed(float(pwm), self.points) / full

    # -- integration ----------------------------------------------------
    def step(self, t: Telemetry, dt: float) -> VehicleState:
        s = self.s
        if self.blocked:
            s.v = s.v_target = 0.0
            return s
        n, delta_t = self.steering_from_telemetry(t)
        v_t = self.propulsion_from_telemetry(t)
        s.steer_norm, s.v_target = n, v_t
        v_prev = s.v
        if not self.dyn_on:
            s.delta, s.v = delta_t, v_t
            dt_int = dt
        else:
            dt_int = dt
            if dt > 0:
                if v_t == 0.0:
                    # stop: applied at once from the latest telemetry; brake hard, then snap to exactly 0
                    if abs(s.v) <= STOP_SNAP_SPEED:
                        s.v = 0.0
                    else:
                        s.v = math.copysign(max(0.0, abs(s.v) - MAX_SPEED_MS / BRAKE_TIME * dt), s.v)
                        if abs(s.v) <= STOP_SNAP_SPEED:
                            s.v = 0.0
                else:
                    rate = MAX_SPEED_MS / (ACCEL_TIME if abs(v_t) > abs(s.v) else SLOW_TIME)
                    s.v += max(-rate * dt, min(rate * dt, v_t - s.v))
                # steering: wheel angle slews toward the target
                step = self.steer_rate * dt
                s.delta += max(-step, min(step, delta_t - s.delta))
        v, delta = (0.5 * (v_prev + s.v) if self.dyn_on else s.v), s.delta     # trapezoid over the step
        if dt_int > 0:
            # integrate in small steps for accuracy
            steps = max(1, int(math.ceil(dt_int / 0.01)))
            h = dt_int / steps
            for _ in range(steps):
                s.psi += v / self.L * math.tan(delta) * h
                s.x += -math.sin(s.psi) * v * h
                s.y += math.cos(s.psi) * v * h
                s.distance += abs(v) * h
            s.sim_time += dt_int
        return s

    def freeze(self):
        """USB/ESP data lost for longer than usb.loss_timeout_ms: stop (before that the last state is held)."""
        self.s.v = 0.0
        self.s.v_target = 0.0
