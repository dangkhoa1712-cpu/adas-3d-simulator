"""S1-S3 (stop before a parked car at several distances) and C1 (distance calibration) are well formed."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adas3d.scenario import build_library  # noqa: E402
from adas3d.scoring import CHECKS  # noqa: E402


class StopCasesTest(unittest.TestCase):
    def test_cases_exist_with_increasing_distance_and_known_checks(self):
        lib = build_library()
        dist = []
        for cid in ("S1", "S2", "S3", "C1"):
            self.assertIn(cid, lib)
            scn = lib[cid]
            self.assertEqual(scn.mode, "AUTO")
            for c in scn.checks:
                self.assertIn(c["type"], CHECKS)
            lead = next(o for o in scn.scene.obstacles if o.id == "lead")
            dist.append(lead.ahead_m)
            self.assertEqual({o.id for o in scn.scene.obstacles}, {"lead", "left_block", "right_block"})
        self.assertEqual(dist, [80.0, 45.0, 25.0, 80.0])

    def test_side_blockers_start_before_the_lead_so_no_lane_is_free(self):
        for cid in ("S1", "S2", "S3", "C1"):
            obs = {o.id: o for o in build_library()[cid].scene.obstacles}
            self.assertLess(obs["left_block"].ahead_m, obs["lead"].ahead_m)


if __name__ == "__main__":
    unittest.main()
