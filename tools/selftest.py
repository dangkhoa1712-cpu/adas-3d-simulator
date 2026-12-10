"""Headless-ish self test with FAKE telemetry: exercises the real app loop, runner, logs, scoring."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adas3d import clock  # noqa: E402
from adas3d.app import App  # noqa: E402


def run_selftest(args):
    args.offscreen = not os.environ.get('SELFTEST_WINDOW')
    app = App(args)
    app.monitor.ask = lambda *a, **k: True
    case = os.environ.get("SELFTEST_CASE", "M1")
    t0 = clock.now()
    state = {"step": 0}
    out = ROOT / "logs" / "selftest"
    out.mkdir(parents=True, exist_ok=True)

    def script():
        t = clock.now() - t0
        if state["step"] == 0 and t > 1.0:
            app.monitor.cmb.current(app.monitor.ids.index(case))
            app.monitor._sel()
            app.reset_scene()
            state["step"] = 1
        elif state["step"] == 1 and t > 1.5:
            app.start_case()
            if os.environ.get("SELFTEST_DRIVE") and app.fake_esp:      # AUTO cases need the Pi; drive the fake ESP by hand
                app.fake_esp.set_drive(1, 100)
            state["step"] = 2
        elif state["step"] == 2 and t > 1.5 + args.selftest * 0.5:
            print("screenshot:", app.camera.screenshot(str(out / "mid.png")))
            try:
                from PIL import ImageGrab
                r = app.root
                bbox = (r.winfo_rootx(), r.winfo_rooty(), r.winfo_rootx() + r.winfo_width(), r.winfo_rooty() + r.winfo_height())
                ImageGrab.grab(bbox=bbox).save(out / "monitor.png")
                ImageGrab.grab().save(out / "screen.png")
                print("monitor screenshot saved", bbox)
            except Exception as exc:  # Pillow optional
                print("monitor screenshot skipped:", exc)
            state["step"] = 3
        elif state["step"] == 3 and (t > 1.5 + args.selftest or app.runner.state != "RUNNING"):
            app.finish_case()
            app.export_report()
            r = app.runner.result
            print("RESULT:", r["verdict"], "|", r["reason"][:120], "| frames", r["telemetry_frames"], "| log", r["log_dir"])
            print("ego distance", round(app.vehicle.s.distance, 1), "m")
            app.quit()
            return
        app.root.after(50, script)

    app.root.after(50, script)
    app.run()
