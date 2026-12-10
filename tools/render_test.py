"""Offscreen render check: saves PNGs of the dash-cam scene (no hardware needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adas3d.camera_view import CameraScene  # noqa: E402
from adas3d.config import load_config  # noqa: E402
from adas3d.scenario import build_library  # noqa: E402
from adas3d.world import World  # noqa: E402


def main(case="A2", out="logs/render_test", ahead=0.0):
    cfg = load_config()
    scn = build_library()[case]
    w = World(scn.scene)
    cs = CameraScene(cfg, w, offscreen="--window" not in sys.argv)
    Path(out).mkdir(parents=True, exist_ok=True)
    ego_x = w.road.lane_center(scn.scene.start_lane)
    for k, y in enumerate((0.0, 25.0, 45.0)):
        cs.update_ego(ego_x, y, 0.0)
        for _ in range(3):
            cs.render_frame()
        p = f"{out}/{case}_y{int(y)}.png"
        print(p, cs.screenshot(p))
    cs.destroy()


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if not a.startswith("--")])
