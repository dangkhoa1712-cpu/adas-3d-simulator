"""Panda3D camera window: the ONLY thing the real OV5647 should film.

No text, no overlays, no detection boxes, no shake, no transitions. The camera is rigidly
attached to the virtual car (dash-cam). Everything else lives in the monitor window.
"""
from __future__ import annotations

import math
import random

from panda3d.core import (AmbientLight, CardMaker, DirectionalLight, Fog, NodePath, WindowProperties,
                          loadPrcFileData)

from . import models3d
from .world import World


def configure_prc(cfg: dict, offscreen: bool = False):
    cam = cfg["camera"]
    w, h = cam["size"]
    lines = [
        f"win-size {w} {h}",
        "show-frame-rate-meter #f",
        "sync-video #t",
        "framebuffer-multisample 1",
        "multisamples 4",
        "textures-power-2 none",
        "audio-library-name null",
        "notify-level warning",
        "window-title ADAS camera view",
        "clock-mode normal",          # frame pacing is done by the app loop (camera.fps)
        f"win-origin {cam['origin'][0]} {cam['origin'][1]}",
    ]
    if cam.get("fullscreen"):
        lines.append("fullscreen #t")
    if cam.get("borderless"):
        lines.append("undecorated #t")
    if offscreen:
        lines.append("window-type offscreen")
    for ln in lines:
        loadPrcFileData("", ln)


class CameraScene:
    def __init__(self, cfg: dict, world: World, offscreen: bool = False):
        configure_prc(cfg, offscreen)
        from direct.showbase.ShowBase import ShowBase
        self.cfg = cfg
        self.base = ShowBase()
        self.base.disableMouse()
        self.base.setBackgroundColor(0.78, 0.86, 0.95)
        self.render = self.base.render
        self.sky = models3d.make_sky(self.render)
        self.road_np: NodePath | None = None
        self.ego = self.render.attachNewNode("ego")
        self.obs_np: dict[str, NodePath] = {}
        self._lights()
        self.world: World | None = None
        self.set_world(world)
        self.apply_camera_cfg()
        # No key bindings except F11 (borderless fullscreen toggle). Nothing is drawn on screen.
        self.base.accept("f11", self.toggle_fullscreen)
        if hasattr(self.base.win, "setCloseRequestEvent"):
            self.base.win.setCloseRequestEvent("camera-close")
        self.closed = False
        self.base.accept("camera-close", self._on_close)
        # Scripted image loss (test scenarios): "normal" | "freeze" | "black".
        #   freeze: the picture stops updating (scene nodes are no longer moved) = a frozen video frame.
        #   black : lens covered. The simulation itself keeps running either way.
        self.vision = "normal"
        cm = CardMaker("cover")
        cm.setFrame(-1, 1, -1, 1)
        self._cover = self.base.render2d.attachNewNode(cm.generate())
        self._cover.setColor(0, 0, 0, 1)
        self._cover.hide()

    def set_vision(self, mode: str):
        if mode not in ("normal", "freeze", "black"):
            raise ValueError(f"unknown vision mode {mode!r}")
        self.vision = mode
        if mode == "black":
            self._cover.show()
        else:
            self._cover.hide()

    # ---------------------------------------------------------------- scene
    def _lights(self):
        sun = DirectionalLight("sun")
        sun.setColor((1.05, 1.0, 0.92, 1))
        sn = self.render.attachNewNode(sun)
        sn.setHpr(-35, -52, 0)
        self.render.setLight(sn)
        amb = AmbientLight("amb")
        amb.setColor((0.50, 0.55, 0.62, 1))
        self.render.setLight(self.render.attachNewNode(amb))
        fog = Fog("haze")
        fog.setColor(0.80, 0.88, 0.96)
        fog.setExpDensity(0.0006)
        self.render.setFog(fog)

    def set_world(self, world: World):
        self.world = world
        self.vision = "normal"
        if hasattr(self, "_cover"):
            self._cover.hide()
        if self.road_np is not None:
            self.road_np.removeNode()
        self.road_np = models3d.make_road(world.road, self.render, seed=world.scene.seed, marks=self.cfg.get("markings"))
        for n in self.obs_np.values():
            n.removeNode()
        self.obs_np.clear()
        rng = random.Random(world.scene.seed)
        colors = list(models3d.PAINTS)
        for o in world.obstacles:
            color = o.color or rng.choice(colors)
            holder = self.render.attachNewNode(f"obs_{o.id}")
            body = models3d.make_truck(color) if o.kind == "truck" else models3d.make_car(color)
            body.reparentTo(holder)
            # model origin is rear axle; centre the model on the obstacle centre
            body.setY(-(o.length / 2 - 0.9) if o.kind == "car" else -(o.length / 2 - 0.9))
            models3d.blob_shadow(o.length, o.width, holder).setY(0)
            self.obs_np[o.id] = holder
        self.sync_obstacles()

    def sync_obstacles(self):
        if self.vision == "freeze":
            return
        for o in self.world.obstacles:
            n = self.obs_np.get(o.id)
            if n is not None:
                n.setPos(o.x, o.y, 0)
                n.setH(math.degrees(o.psi))

    # ---------------------------------------------------------------- camera
    def apply_camera_cfg(self):
        c = self.cfg["camera"]
        cam = self.base.camera
        cam.reparentTo(self.ego)
        cam.setPos(*c["pos"])
        cam.setHpr(c["heading_deg"], c["pitch_deg"], c["roll_deg"])
        lens = self.base.camLens
        lens.setNearFar(0.15, 4000.0)
        lens.setAspectRatio(self.base.getAspectRatio() or 16 / 9)
        lens.setFov(c["hfov_deg"])

    def set_camera(self, **kw):
        c = self.cfg["camera"]
        if "pos" in kw:
            c["pos"] = list(kw["pos"])
        for k in ("pitch_deg", "heading_deg", "roll_deg", "hfov_deg"):
            if k in kw:
                c[k] = float(kw[k])
        self.apply_camera_cfg()

    def update_ego(self, x, y, psi):
        if self.vision == "freeze":
            return
        self.ego.setPos(x, y, 0)
        self.ego.setH(math.degrees(psi))
        self.sky.setPos(x, y, 0)

    # ---------------------------------------------------------------- window
    def toggle_fullscreen(self):
        p = WindowProperties()
        p.setFullscreen(not self.base.win.isFullscreen())
        if not self.base.win.isFullscreen():
            p.setSize(*self.cfg["camera"]["size"])
        self.base.win.requestProperties(p)

    def _on_close(self):
        self.closed = True

    def render_frame(self):
        self.base.taskMgr.step()

    def screenshot(self, path: str) -> bool:
        from panda3d.core import Filename
        return self.base.win.saveScreenshot(Filename.fromOsSpecific(path))

    def destroy(self):
        try:
            self.base.destroy()
        except Exception:  # noqa: BLE001
            pass
