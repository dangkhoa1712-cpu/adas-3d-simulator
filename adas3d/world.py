"""Scene description and GROUND TRUTH (used only for scoring and rendering).

Nothing here is sent to the Raspberry Pi. Distances, lane offsets and collisions are simulation
data used to grade a run, not measurements made by the Pi and not an input of the virtual car.

Road geometry: the road centre line is x = center_x(y). It is straight unless `RoadSpec.curve`
is set to a gentle lateral bump (y_start, length, amplitude). All lateral quantities are measured
from that centre line (positive = right), so lane offsets stay meaningful on the bend.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

CAR = dict(length=4.5, width=1.8, height=1.45)
TRUCK = dict(length=8.6, width=2.5, height=3.3)
KINDS = {"car": CAR, "truck": TRUCK}


@dataclass
class Obstacle:
    id: str
    kind: str                      # car | truck
    lane: int                      # 0 = leftmost lane
    ahead_m: float                 # distance ahead of ego origin at scene start (centre)
    speed: float = 0.0             # m/s along +y (0 = parked/stopped)
    lateral_m: float = 0.0         # offset from lane centre
    color: str | None = None
    heading_deg: float = 0.0
    # Optional scripted lane change (cut-in). Ground-truth scripting only; the Pi never sees it.
    #   {"when_ahead_m": gap at which it starts, "to_lane": int, "duration_s": float}
    cut: dict | None = None
    # runtime
    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    lat: float = 0.0               # lateral position from road centre line
    cut_t: float | None = None     # elapsed time of the running lane change (None = not started)
    cut_from: float = 0.0
    cut_done: bool = False

    @property
    def length(self):
        return KINDS[self.kind]["length"]

    @property
    def width(self):
        return KINDS[self.kind]["width"]

    def corners(self):
        return obb_corners(self.x, self.y, self.psi, self.length, self.width, center=True)


@dataclass
class RoadSpec:
    lanes: int = 3
    lane_width: float = 3.5
    length: float = 700.0
    shoulder: float = 2.5
    marking_gap: tuple[float, float] | None = None   # y-range with NO lane markings (R2)
    # (y_start, length_m, amplitude_m): centre line shifts right by up to `amplitude` and comes back,
    # cx(y) = A * (1 - cos(2 pi u)) / 2, u in [0,1]. Zero slope at both ends (no kink).
    curve: tuple[float, float, float] | None = None

    @property
    def half_width(self):
        return self.lanes * self.lane_width / 2

    # -- centre line ---------------------------------------------------------
    def center_x(self, y: float) -> float:
        if not self.curve:
            return 0.0
        y0, per, amp = self.curve
        if y <= y0 or y >= y0 + per:
            return 0.0
        u = (y - y0) / per
        return amp * (1.0 - math.cos(2.0 * math.pi * u)) / 2.0

    def slope(self, y: float) -> float:
        """dx/dy of the centre line."""
        if not self.curve:
            return 0.0
        y0, per, amp = self.curve
        if y <= y0 or y >= y0 + per:
            return 0.0
        u = (y - y0) / per
        return amp * math.pi / per * math.sin(2.0 * math.pi * u)

    def heading(self, y: float) -> float:
        """Heading psi (same convention as the vehicle: + = left) of a car driving along the road."""
        return -math.atan(self.slope(y))

    def cos_theta(self, y: float) -> float:
        return math.cos(math.atan(self.slope(y)))

    # -- lanes ---------------------------------------------------------------
    def lane_lateral(self, lane: int) -> float:
        """Lateral position of a lane centre relative to the road centre line."""
        return (lane - (self.lanes - 1) / 2) * self.lane_width

    def lane_center(self, lane: int, y: float = 0.0) -> float:
        """World x of the lane centre at longitudinal position y."""
        return self.center_x(y) + self.lane_lateral(lane) / self.cos_theta(y)

    def lateral(self, x: float, y: float) -> float:
        """Signed lateral distance of point (x, y) from the road centre line (+ = right)."""
        return (x - self.center_x(y)) * self.cos_theta(y)

    def lane_of_x(self, x: float, y: float = 0.0) -> int:
        i = int(math.floor(self.lateral(x, y) / self.lane_width + self.lanes / 2))
        return max(0, min(self.lanes - 1, i))


def obb_corners(x, y, psi, length, width, center=False, ref_rear=True):
    """Corners of an oriented box. Ego origin is the rear axle: box spans y in [-0.9, L-0.9]
    unless center=True (box centred on x,y)."""
    if center:
        y0, y1 = -length / 2, length / 2
    else:
        y0, y1 = -0.9, length - 0.9
    hw = width / 2
    pts = [(-hw, y0), (hw, y0), (hw, y1), (-hw, y1)]
    c, s = math.cos(psi), math.sin(psi)
    # rotate by psi (CCW): x' = x cos - y sin ; y' = x sin + y cos
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in pts]


def _axes(poly):
    out = []
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        ex, ey = x2 - x1, y2 - y1
        n = math.hypot(ex, ey) or 1.0
        out.append((-ey / n, ex / n))
    return out


def polys_overlap(a, b) -> bool:
    for ax, ay in _axes(a) + _axes(b):
        pa = [px * ax + py * ay for px, py in a]
        pb = [px * ax + py * ay for px, py in b]
        if max(pa) < min(pb) or max(pb) < min(pa):
            return False
    return True


def _pt_seg(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    n = dx * dx + dy * dy
    t = 0.0 if n == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / n))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def poly_distance(a, b) -> float:
    """Minimum distance between two convex polygons (0 if they overlap)."""
    if polys_overlap(a, b):
        return 0.0
    best = float("inf")
    for P, Q in ((a, b), (b, a)):
        for px, py in P:
            for i in range(len(Q)):
                ax, ay = Q[i]
                bx, by = Q[(i + 1) % len(Q)]
                best = min(best, _pt_seg(px, py, ax, ay, bx, by))
    return best


@dataclass
class SceneConfig:
    id: str = "scene"
    road: RoadSpec = field(default_factory=RoadSpec)
    start_lane: int = 1
    obstacles: list[Obstacle] = field(default_factory=list)
    seed: int = 0
    description: str = ""
    start_offset_m: float = 0.0     # ego starts this far from the start-lane centre (+ = right)
    steer_bias_deg: float = 0.0     # systematic wheel-angle disturbance of the virtual car (+ = left)

    def to_dict(self):
        return {
            "id": self.id, "seed": self.seed, "start_lane": self.start_lane,
            "start_offset_m": self.start_offset_m, "steer_bias_deg": self.steer_bias_deg,
            "road": {"lanes": self.road.lanes, "lane_width": self.road.lane_width,
                     "length": self.road.length,
                     "marking_gap": list(self.road.marking_gap) if self.road.marking_gap else None,
                     "curve": list(self.road.curve) if self.road.curve else None},
            "obstacles": [{"id": o.id, "kind": o.kind, "lane": o.lane, "ahead_m": o.ahead_m,
                           "speed": o.speed, "lateral_m": o.lateral_m, "color": o.color, "cut": o.cut}
                          for o in self.obstacles],
            "description": self.description,
        }


@dataclass
class TruthFrame:
    t: float
    ego_x: float
    ego_y: float
    ego_psi: float
    ego_v: float
    lane: int
    lane_offset: dict          # lane index -> lateral offset of ego centre to that lane centre
    front_gap: float | None    # bumper-to-bumper gap to nearest obstacle ahead overlapping ego path width
    front_id: str | None
    collision: str | None
    out_of_road: bool
    heading_err: float = 0.0   # ego heading minus road tangent heading (rad, + = pointing left of the road)
    min_dist: float | None = None   # min body-to-body distance to any obstacle within 40 m (0 = contact)


class World:
    def __init__(self, scene: SceneConfig):
        self.scene = scene
        self.road = scene.road
        self.rng = random.Random(scene.seed)
        self.obstacles = [self._clone(o) for o in scene.obstacles]
        self.reset_obstacles(0.0)

    @staticmethod
    def _clone(o: Obstacle) -> Obstacle:
        return Obstacle(**{k: getattr(o, k) for k in
                           ("id", "kind", "lane", "ahead_m", "speed", "lateral_m", "color", "heading_deg", "cut")})

    def _place(self, o: Obstacle):
        o.x = self.road.center_x(o.y) + o.lat / self.road.cos_theta(o.y)

    def reset_obstacles(self, ego_y: float):
        for o in self.obstacles:
            o.y = ego_y + o.ahead_m
            o.lat = self.road.lane_lateral(o.lane) + o.lateral_m
            o.cut_t, o.cut_done = None, False
            self._place(o)
            o.psi = self.road.heading(o.y) + math.radians(o.heading_deg)

    def step(self, dt: float, ego_y: float | None = None, t_run: float | None = None) -> list[dict]:
        """Advance traffic. Returns ground-truth world events (e.g. a cut-in starting).

        ego_y / t_run are None before the run starts: scripted cut-in vehicles then stay parked at their
        start position (they must not drift away before the test), and no cut-in can be triggered.
        A cut-in starts when the ego is within cut["when_ahead_m"], or (fallback, so the test cannot hang
        when the ego is slow or stopped) when the run time reaches cut["at_s"]."""
        events: list[dict] = []
        for o in self.obstacles:
            yaw_extra = 0.0
            if o.cut and not o.cut_done and o.cut_t is None and ego_y is None and t_run is None:
                continue                                   # parked until the run starts
            if o.speed:
                o.y += o.speed * dt
            if o.cut and not o.cut_done:
                by_gap = ego_y is not None and (o.y - ego_y) <= o.cut["when_ahead_m"]
                by_time = t_run is not None and "at_s" in o.cut and t_run >= o.cut["at_s"]
                if o.cut_t is None and (by_gap or by_time):
                    o.cut_t, o.cut_from = 0.0, o.lat
                    events.append({"name": "cut_in_start", "id": o.id, "to_lane": o.cut["to_lane"]})
                if o.cut_t is not None:
                    dur = max(float(o.cut.get("duration_s", 2.0)), 0.2)
                    o.cut_t += dt
                    p = min(1.0, o.cut_t / dur)
                    sm = p * p * (3 - 2 * p)
                    to = self.road.lane_lateral(o.cut["to_lane"])
                    o.lat = o.cut_from + (to - o.cut_from) * sm
                    vlat = (to - o.cut_from) * (6 * p * (1 - p)) / dur
                    yaw_extra = -math.atan2(vlat, max(o.speed, 0.5))
                    if p >= 1.0:
                        o.cut_done, o.lane = True, o.cut["to_lane"]
                        events.append({"name": "cut_in_done", "id": o.id, "to_lane": o.lane})
                        yaw_extra = 0.0
            self._place(o)
            o.psi = self.road.heading(o.y) + math.radians(o.heading_deg) + yaw_extra
        return events

    def truth(self, t: float, ego_x, ego_y, ego_psi, ego_v, car_len, car_w) -> TruthFrame:
        road = self.road
        ego = obb_corners(ego_x, ego_y, ego_psi, car_len, car_w)
        lat = road.lateral(ego_x, ego_y)
        offs = {i: lat - road.lane_lateral(i) for i in range(road.lanes)}
        lane = min(offs, key=lambda i: abs(offs[i]))
        collision = None
        mind = None
        for o in self.obstacles:
            poly = o.corners()
            if polys_overlap(ego, poly):
                collision = collision or o.id
                mind = 0.0
            elif abs(o.y - ego_y) < 40.0:
                d = poly_distance(ego, poly)
                mind = d if mind is None else min(mind, d)
        hw = road.half_width
        out = any(abs(road.lateral(px, py)) > hw for px, py in ego)
        gap, gid = None, None
        for o in self.obstacles:
            # lateral overlap with the ego swept path (ignoring heading for a simple metric)
            if abs(road.lateral(o.x, o.y) - lat) < (o.width + car_w) / 2 + 0.2:
                g = (o.y - o.length / 2) - (ego_y + car_len - 0.9)
                if g >= -0.01 and (gap is None or g < gap):
                    gap, gid = g, o.id
        herr = (ego_psi - road.heading(ego_y) + math.pi) % (2 * math.pi) - math.pi
        return TruthFrame(t, ego_x, ego_y, ego_psi, ego_v, lane, offs, gap, gid, collision, out, herr, mind)
