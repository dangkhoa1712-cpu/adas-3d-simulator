"""Unit tests for Dual-Pass Panda3D Dataset Generator & Semantic/Instance GT invariants."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST3D_ROOT = PROJECT_ROOT.parent / "Test_adas_3D"
for p in (PROJECT_ROOT, TEST3D_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from adas3d.world import RoadSpec  # noqa: E402
from dataset_generator.renderer import DualPassRenderer, SimObstacleSpec  # noqa: E402


class TestDualPassGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer = DualPassRenderer(width=320, height=240)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.destroy()

    def test_pixel_exact_color_id_and_safety_invariants(self):
        road = RoadSpec(lanes=2, lane_width=3.5, length=160.0, shoulder=1.8, curve=(10.0, 90.0, 5.0))
        marks = {
            "edge_width_m": 0.16,
            "lane_width_m": 0.15,
            "brightness": 0.92,
            "divider_styles": ["dashed"],
            "lane_style": "dashed",
            "edge_style": "solid",
            "dash_m": 3.0,
            "gap_m": 5.0,
        }
        obs = [
            SimObstacleSpec(instance_id=1, kind="car", lane=0, ahead_m=14.0, y=14.0),
            SimObstacleSpec(instance_id=2, kind="cone", lane=1, ahead_m=9.5, y=9.5),
            SimObstacleSpec(instance_id=3, kind="barrier", lane=1, ahead_m=22.0, y=22.0),
        ]
        lighting = {"sun_hpr": [-35.0, -48.0, 0.0], "sun_intensity": 1.0, "ambient": 0.5, "fog_density": 0.0005}
        self.renderer.setup_scenario(road, marks, obs, lighting, asphalt_base=0.28, cast_shadows=True, seed=42)

        ego_x = road.lane_center(0, 0.0)
        cam_cfg = {"pos": [0.0, 0.6, 1.22], "hfov_deg": 66.0, "pitch_deg": -3.2, "yaw_deg": 0.0, "roll_deg": 0.0}
        out = self.renderer.capture(ego_x, 0.0, road.heading(0.0), cam_cfg)

        rgb = out["rgb"]
        id_raw = out["id_raw"]
        rm = out["road_mask"]
        lm = out["lane_mask"]
        objs = out["objects"]

        self.assertEqual(rgb.shape, (240, 320, 3))
        self.assertEqual(rm.shape, (240, 320))
        self.assertEqual(lm.shape, (240, 320))

        # 1. Verify zero anti-aliasing color bleed in Pass 2 ID image:
        # Every Red pixel must be within +-2 of {0, 100, 200}
        r_vals = np.unique(id_raw[:, :, 0])
        for v in r_vals:
            self.assertTrue(any(abs(int(v) - target) <= 2 for target in (0, 100, 200)), f"Bleed R value: {v}")

        # Every Green pixel must be within +-2 of {0, 50, 100, 150, 200}
        g_vals = np.unique(id_raw[:, :, 1])
        for v in g_vals:
            self.assertTrue(any(abs(int(v) - target) <= 2 for target in (0, 50, 100, 150, 200)), f"Bleed G value: {v}")

        # 2. All visible lane markings must also be marked as drivable_road (1)
        lane_pixels = lm > 0
        self.assertGreater(int(np.count_nonzero(lane_pixels)), 50)
        self.assertTrue(np.all(rm[lane_pixels] == 1), "Lane pixels must belong to drivable_road=1")

        # 3. All 3 obstacles should be detected and excluded from drivable_road
        self.assertEqual(len(objs), 3)
        b_ch = id_raw[:, :, 2].astype(np.int16)
        obs_pixels = b_ch >= 2
        self.assertTrue(np.all(rm[obs_pixels] == 0), "Obstacle pixels must NOT be marked drivable_road")
        self.assertTrue(np.all(lm[obs_pixels] == 0), "Occluded lane under obstacle must NOT be marked visible lane")


if __name__ == "__main__":
    unittest.main()
