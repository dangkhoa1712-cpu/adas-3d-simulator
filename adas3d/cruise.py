"""Cruise (free-run) demo for FAKE mode: endless road + continuous traffic.

Purpose: let the camera film a never-ending drive so the Pi's lane / vehicle detection can be
eyeballed without running a scored case. Nothing here is scored or sent to the Pi.

* Road is finite (700 m) so the world is wrapped: when ego passes WRAP_AT, ego and all traffic are
  shifted back by WRAP_BY (a multiple of the 9 m dash period, so markings look continuous).
* Traffic slots are recycled: once far behind, a slot respawns ahead in a random lane.
* Vehicles in ego's lane move faster than ego (never run into them); other lanes get parked or slow
  vehicles. Ego steering is still the operator's (servo slider); the sim does not steer.
"""
from __future__ import annotations

import random

from .world import Obstacle, RoadSpec, SceneConfig, World

WRAP_AT = 400.0
WRAP_BY = 360.0          # 40 * (dash 3 + gap 6)
SPAWN_MIN, SPAWN_MAX = 70.0, 260.0
DESPAWN_BEHIND = 25.0


def build_scene(seed: int = 7) -> SceneConfig:
    rng = random.Random(seed)
    kinds = ["car"] * 7 + ["truck"] * 2
    obs = [Obstacle(id=f"t{i}", kind=k, lane=rng.randint(0, 2), ahead_m=40 + i * 25 + rng.uniform(0, 10))
           for i, k in enumerate(kinds)]
    return SceneConfig(id="cruise", road=RoadSpec(), start_lane=1, obstacles=obs, seed=seed,
                       description="free-run cruise with traffic")


class Cruise:
    def __init__(self, world: World, seed: int = 7):
        self.world = world
        self.rng = random.Random(seed + 1)
        for o in world.obstacles:
            self._roll_motion(o, ego_lane=1, ego_v=6.0)

    def _roll_motion(self, o: Obstacle, ego_lane: int, ego_v: float):
        if o.lane == ego_lane:
            o.speed = ego_v + self.rng.uniform(1.0, 3.0)
        else:
            o.speed = self.rng.choice([0.0, 0.0, ego_v * 0.5, ego_v * 0.8])

    def _free(self, lane: int, y: float, length: float) -> bool:
        x = self.world.road.lane_center(lane)
        return all(abs(o.x - x) > 0.5 or abs(o.y - y) > (o.length + length) / 2 + 12.0
                   for o in self.world.obstacles)

    def step(self, ego_x: float, ego_y: float, ego_v: float, dt: float) -> float:
        """Advance traffic. Returns y-shift applied (0 or WRAP_BY) so the caller can shift ego."""
        w = self.world
        w.step(dt)
        ego_lane = w.road.lane_of_x(ego_x)
        shift = 0.0
        if ego_y > WRAP_AT:
            shift = WRAP_BY
            for o in w.obstacles:
                o.y -= shift
            ego_y -= shift
        for o in w.obstacles:
            if o.y < ego_y - DESPAWN_BEHIND or o.y > ego_y + 320.0:
                for _ in range(8):
                    lane = self.rng.randint(0, 2)
                    y = ego_y + self.rng.uniform(SPAWN_MIN, SPAWN_MAX)
                    if self._free(lane, y, o.length):
                        o.lane, o.y, o.x = lane, y, w.road.lane_center(lane)
                        break
                self._roll_motion(o, ego_lane, max(ego_v, 3.0))
        return shift
