import unittest

import numpy as np

from deployment.ego_lane import EgoLaneTracker


def scene(dividers=(200, 400), shift=0):
    road = np.zeros((240, 640), np.uint8)
    lane = np.zeros_like(road)
    for y in range(90, 240):
        offset = int(shift * (240 - y) / 150)
        road[y, max(0, 20 + offset):min(640, 621 + offset)] = 1
        for x in dividers:
            lane[y, max(0, x + offset - 2):min(640, x + offset + 3)] = 1
    return road, lane


class TestEgoLane(unittest.TestCase):
    def test_each_lane_uses_its_own_center(self):
        for lines, expected in [((360, 520), 190), ((200, 400), 300), ((100, 260), 440)]:
            with self.subTest(lines=lines):
                tracker = EgoLaneTracker()
                bounds = tracker.update(*scene(lines))
                self.assertAlmostEqual(bounds[-1, 1:].mean(), expected, delta=3)

    def test_curve_preserves_outer_lane_identity(self):
        bounds = EgoLaneTracker().update(*scene((360, 520), shift=80))
        # Still follows the left lane at the horizon, not the road center.
        self.assertLess(bounds[0, 1:].mean(), 300)
        self.assertGreater(bounds[0, 1:].mean(), bounds[-1, 1:].mean())

    def test_missing_markings_do_not_invent_middle_lane(self):
        # Unmarked road: the whole drivable road is one lane (road edges), never a guessed middle third.
        road, lane = scene(())
        tracker = EgoLaneTracker()
        bounds = tracker.update(road, lane)
        self.assertEqual(tracker.status, 'observed')
        self.assertAlmostEqual(bounds[-1, 1], 20, delta=4)
        self.assertAlmostEqual(bounds[-1, 2], 620, delta=4)

    def test_dropout_is_bounded(self):
        tracker = EgoLaneTracker(max_missing=2)
        road, lane = scene((360, 520))
        expected = tracker.update(road, lane)
        for _ in range(2):
            np.testing.assert_array_equal(tracker.update(road, lane * 0), expected)
            self.assertEqual(tracker.status, 'held')
        self.assertEqual(len(tracker.update(road, lane * 0)), 0)

    def test_switch_lane_without_averaging_two_lanes(self):
        tracker = EgoLaneTracker()
        tracker.update(*scene((360, 520)))
        bounds = tracker.update(*scene((100, 260)))
        self.assertAlmostEqual(bounds[-1, 1:].mean(), 440, delta=3)

    def test_empty_road_clears_track_and_resolution_resets(self):
        tracker = EgoLaneTracker()
        road, lane = scene()
        tracker.update(road, lane)
        self.assertEqual(len(tracker.update(road * 0, lane * 0)), 0)
        tracker.update(road, lane)
        # New resolution: no stale 640-px geometry may leak into the 320-px frame.
        bounds = tracker.update(np.ones((120, 320), np.uint8), np.zeros((120, 320), np.uint8))
        if len(bounds):
            self.assertLessEqual(float(bounds[:, 2].max()), 320)
            self.assertLessEqual(float(bounds[:, 0].max()), 120)

    def test_dashed_perspective_with_boundary_outside_image(self):
        road = np.zeros((240, 640), np.uint8)
        lane = np.zeros_like(road)
        for y in range(100, 240):
            road[y] = 1
            if y % 30 < 18:
                for x in (int(280 - 2.5 * (y - 100)), int(330 + 1.8 * (y - 100))):
                    if 2 <= x < 638:
                        lane[y, x - 2:x + 3] = 1
        bounds = EgoLaneTracker().update(road, lane)
        self.assertGreater(len(bounds), 0)
        y, left, right = bounds[-1]
        expected = (280 - 2.5 * (y - 100) + 330 + 1.8 * (y - 100)) / 2
        self.assertLess(left, 0)
        self.assertAlmostEqual((left + right) / 2, expected, delta=8)


if __name__ == '__main__':
    unittest.main()
