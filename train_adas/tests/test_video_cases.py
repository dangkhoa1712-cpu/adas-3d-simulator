"""Regression unit tests for Video Test Cases (side-lane cruising, long dash gaps, window chrome, NMS)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.ego_lane import EgoLaneTracker  # noqa: E402
from deployment.pi_adas_adapter import PiADASModelAdapter  # noqa: E402


class TestVideoLaneAndNMSRegressions(unittest.TestCase):
    def test_rightmost_lane_and_long_dash_gap_no_collapse(self):
        """Regression for seq_0675 (right-lane triangle collapse) & seq_0765 (80% dash-gap cutoff)."""
        h, w = 480, 640
        road = np.zeros((h, w), dtype=np.uint8)
        lane_mc = np.zeros((h, w), dtype=np.uint8)

        # Construct 3-lane perspective road from horizon y=220 down to y=479 with mild right bend
        for y in range(220, h):
            t = (y - 220) / float(h - 1 - 220)
            bend = 35.0 * ((1.0 - t) ** 2)
            half_w = 35.0 + 360.0 * t
            cx = 320.0 + bend - 110.0 * t  # Ego shifted into RIGHTMOST lane!
            xl = int(round(max(0, cx - half_w)))
            xr = int(round(min(w - 1, cx + half_w)))
            road[y, xl : xr + 1] = 1
            if cx - half_w >= 2:
                lane_mc[y, max(0, xl - 1) : min(w, xl + 2)] = 3  # Left solid road edge
            if cx + half_w <= w - 3:
                lane_mc[y, max(0, xr - 2) : min(w, xr + 1)] = 3  # Right solid road edge

            # Two dashed dividers at u=1/3 and u=2/3 with a LONG near-mid gap (y in 295..430 empty!)
            if (235 <= y <= 290) or (435 <= y <= 475):
                for u_div in (1.0 / 3.0, 2.0 / 3.0):
                    xd = int(round((cx - half_w) + u_div * (2.0 * half_w)))
                    if 4 <= xd < w - 4:
                        lane_mc[y, xd - 2 : xd + 3] = 1

        tracker = EgoLaneTracker()
        bounds = tracker.update(road, (lane_mc > 0).astype(np.uint8), lane_multiclass=lane_mc)
        self.assertEqual(tracker.status, "observed")
        # Must cover >= 92% of the full road vertical span (220..479) without dash-gap truncation
        self.assertGreaterEqual(float(bounds[-1, 0]) - float(bounds[0, 0]), 0.92 * (h - 1 - 220))
        # At bottom anchor, vehicle center (w/2 = 320) must be enclosed inside rightmost lane [xl, xr]
        anchor_row = bounds[np.argmin(np.abs(bounds[:, 0] - 430))]
        self.assertLessEqual(float(anchor_row[1]), 320.0)
        self.assertGreaterEqual(float(anchor_row[2]), 320.0)

    def test_window_border_spurious_markings_ignored(self):
        """Regression for TC06: 2px gray OS window frame classified as lane must not pull ego boundary."""
        h, w = 480, 640
        road = np.zeros((h, w), dtype=np.uint8)
        lane_mc = np.zeros((h, w), dtype=np.uint8)
        for y in range(230, h):
            t = (y - 230) / float(h - 1 - 230)
            hw_y = 32.0 + 340.0 * t
            xl = int(round(max(0, 320.0 - hw_y)))
            xr = int(round(min(w - 1, 320.0 + hw_y)))
            road[y, xl : xr + 1] = 1
            if (250 <= y <= 310):
                for u_div in (1.0 / 3.0, 2.0 / 3.0):
                    xd = int(round((320.0 - hw_y) + u_div * (2.0 * hw_y)))
                    if 5 <= xd < w - 5:
                        lane_mc[y, xd - 2 : xd + 3] = 1

        # Inject fake OS window-border yellow/red lane artifacts on bottom & right 2px frame
        lane_mc[h - 2 :, 290:360] = 1
        lane_mc[250:, w - 2 :] = 2

        tracker = EgoLaneTracker()
        bounds = tracker.update(road, (lane_mc > 0).astype(np.uint8), lane_multiclass=lane_mc)
        bot = bounds[-1]
        # Ego center lane at bottom has width ~ 2 * 372 / 3 = ~248 px centered near 320
        self.assertAlmostEqual(0.5 * (float(bot[1]) + float(bot[2])), 320.0, delta=20.0)
        self.assertGreater(float(bot[2] - bot[1]), 190.0)


if __name__ == "__main__":
    unittest.main()
