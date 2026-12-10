"""Dual-Pass Panda3D Offscreen Renderer (Clean RGB + Pixel-Exact Semantic/Instance GT).

Pass 1: Full lighting, procedural asphalt & shadow textures, sky dome, fog, vehicle blob shadows.
Pass 2: Unlit, untextured, non-antialiased Flat Color-ID pass encoding:
  - Red channel   -> Road semantics (0=offroad/blocked, 100=drivable, 200=shoulder)
  - Green channel -> Lane semantics (0=none, 50=div_dashed, 100=div_solid, 150=edge_solid, 200=edge_dashed)
  - Blue channel  -> Object instance index k * 4 (k = 1..50)
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np
from panda3d.core import (
    AmbientLight,
    AntialiasAttrib,
    DirectionalLight,
    Fog,
    LPoint3f,
    LPoint2f,
    NodePath,
    PNMImage,
    TransparencyAttrib,
    loadPrcFileData,
)

from .content3d import (
    EXTENDED_KINDS,
    PAINTS,
    blob_shadow,
    build_labeled_road,
    make_obstacle_node,
    make_sky,
    tag_id_color,
)


@dataclass
class SimObstacleSpec:
    instance_id: int          # 1..50
    kind: str                 # car | truck | cone | barrier
    lane: int
    ahead_m: float
    lateral_m: float = 0.0
    heading_deg: float = 0.0
    is_moving: bool = False
    speed_ms: float = 0.0
    color_name: str | None = None
    # Populated when placed in scene
    x: float = 0.0
    y: float = 0.0
    psi_rad: float = 0.0
    length: float = 0.0
    width: float = 0.0
    height: float = 0.0


def _pnm_to_rgb_numpy(pnm: PNMImage) -> np.ndarray:
    """Convert Panda3D PNMImage to uint8 RGB numpy array [H, W, 3] reliably."""
    w, h = pnm.getXSize(), pnm.getYSize()
    # PNMImage.getRamImage / raw buffer or fast channel extraction via StringStream / buffer
    # Using PNMImage direct byte export in Panda3D 1.10+
    data = pnm.getData() if hasattr(pnm, "getData") else None
    if data is not None:
        arr = np.frombuffer(data, dtype=np.uint8)
        if arr.size == h * w * 3:
            return arr.reshape((h, w, 3)).copy()
        if arr.size == h * w * 4:
            return arr.reshape((h, w, 4))[:, :, :3].copy()
    # Fallback via BMP in-memory stream (fast, uncompressed, exact 8-bit RGB)
    from panda3d.core import StringStream
    ss = StringStream()
    pnm.write(ss, "bmp")
    raw = np.frombuffer(ss.getData(), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class DualPassRenderer:
    def __init__(self, width: int = 640, height: int = 480):
        self.width = int(width)
        self.height = int(height)
        prc_lines = [
            f"win-size {self.width} {self.height}",
            "window-type offscreen",
            "framebuffer-multisample 0",
            "multisamples 0",
            "framebuffer-srgb #f",
            "textures-power-2 none",
            "audio-library-name null",
            "show-frame-rate-meter #f",
            "sync-video #f",
            "notify-level error",
        ]
        for ln in prc_lines:
            loadPrcFileData("", ln)

        from direct.showbase.ShowBase import ShowBase
        self.base = ShowBase(windowType="offscreen")
        self.render = self.base.render
        self.render.setAntialias(AntialiasAttrib.M_none, 100)

        self.sky = make_sky(self.render)
        self.ego = self.render.attachNewNode("ego")
        self.base.camera.reparentTo(self.ego)
        self.base.camLens.setNearFar(0.18, 2500.0)
        self.base.camLens.setAspectRatio(self.width / self.height)

        # Lights & fog
        self._sun_light = DirectionalLight("sun")
        self._sun_np = self.render.attachNewNode(self._sun_light)
        self._amb_light = AmbientLight("amb")
        self._amb_np = self.render.attachNewNode(self._amb_light)
        self._fog = Fog("haze")
        self._bg_rgb = (0.78, 0.86, 0.95)

        self.road_np: NodePath | None = None
        self.obs_holders: dict[int, NodePath] = {}
        self.tagged_nodes: list[NodePath] = []
        self.shadow_nodes: list[NodePath] = []
        self.current_obstacles: list[SimObstacleSpec] = []

    def clear_obstacles_only(self):
        for h in self.obs_holders.values():
            h.removeNode()
        self.obs_holders.clear()
        for sh in self.shadow_nodes:
            sh.removeNode()
        self.shadow_nodes.clear()
        self.tagged_nodes = [n for n in self.tagged_nodes if not n.isEmpty() and not n.getName().startswith(("car", "truck", "cone", "barrier"))]
        self.current_obstacles = []

    def update_obstacles(self, road_spec, obstacles: list[SimObstacleSpec], seed: int):
        """Fast per-frame obstacle replacement without rebuilding the 3D road & FFT asphalt texture."""
        self.clear_obstacles_only()
        rng = random.Random(seed)
        paint_names = list(PAINTS.keys())
        for obs in obstacles:
            if not (1 <= obs.instance_id <= 50):
                raise ValueError(f"instance_id must be in 1..50, got {obs.instance_id}")
            cname = obs.color_name or rng.choice(paint_names)
            obs.color_name = cname
            holder = self.render.attachNewNode(f"obs_{obs.instance_id}")
            body_np, length, width, height = make_obstacle_node(obs.kind, cname, rng)
            body_np.reparentTo(holder)
            obs.length, obs.width, obs.height = length, width, height

            tag_id_color(body_np, (0, 0, obs.instance_id * 4))
            self.tagged_nodes.append(body_np)

            sh_np = blob_shadow(length, width, holder)
            sh_np.setY(0)
            self.shadow_nodes.append(sh_np)

            lat = road_spec.lane_lateral(obs.lane) + obs.lateral_m
            obs.x = road_spec.center_x(obs.y) + lat / road_spec.cos_theta(obs.y)
            obs.psi_rad = road_spec.heading(obs.y) + math.radians(obs.heading_deg)
            holder.setPos(obs.x, obs.y, 0.0)
            holder.setH(math.degrees(obs.psi_rad))
            self.obs_holders[obs.instance_id] = holder

        self.current_obstacles = obstacles
        self._set_rgb_mode()

    def clear_scene(self):
        if self.road_np is not None:
            self.road_np.removeNode()
            self.road_np = None
        for h in self.obs_holders.values():
            h.removeNode()
        self.obs_holders.clear()
        self.tagged_nodes.clear()
        self.shadow_nodes.clear()
        self.current_obstacles = []

    def setup_scenario(
        self,
        road_spec,
        marks_cfg: dict,
        obstacles: list[SimObstacleSpec],
        lighting_cfg: dict,
        asphalt_base: float,
        cast_shadows: bool,
        seed: int,
    ):
        self.clear_scene()
        rng = random.Random(seed)

        # Configure lighting & fog
        sun_i = float(lighting_cfg.get("sun_intensity", 1.0))
        self._sun_light.setColor((1.04 * sun_i, 1.0 * sun_i, 0.93 * sun_i, 1.0))
        self._sun_np.setHpr(*lighting_cfg.get("sun_hpr", [-35.0, -50.0, 0.0]))
        amb_i = float(lighting_cfg.get("ambient", 0.50))
        self._amb_light.setColor((0.92 * amb_i, 0.98 * amb_i, 1.08 * amb_i, 1.0))

        fog_d = float(lighting_cfg.get("fog_density", 0.0005))
        sky_tint = min(1.0, 0.55 + 0.35 * sun_i)
        self._bg_rgb = (0.76 * sky_tint, 0.85 * sky_tint, 0.95 * sky_tint)
        self._fog.setColor(*self._bg_rgb)
        self._fog.setExpDensity(fog_d)

        # Build labeled road
        self.road_np, road_tagged = build_labeled_road(
            road_spec,
            self.render,
            seed=seed,
            marks_cfg=marks_cfg,
            asphalt_base=asphalt_base,
            cast_shadows=cast_shadows,
        )
        self.tagged_nodes.extend(road_tagged)

        # Build obstacles
        paint_names = list(PAINTS.keys())
        for obs in obstacles:
            if not (1 <= obs.instance_id <= 50):
                raise ValueError(f"instance_id must be in 1..50, got {obs.instance_id}")
            cname = obs.color_name or rng.choice(paint_names)
            obs.color_name = cname
            holder = self.render.attachNewNode(f"obs_{obs.instance_id}")
            body_np, length, width, height = make_obstacle_node(obs.kind, cname, rng)
            body_np.reparentTo(holder)
            obs.length, obs.width, obs.height = length, width, height

            # Tag body with unique Blue channel ID = instance_id * 4
            tag_id_color(body_np, (0, 0, obs.instance_id * 4))
            self.tagged_nodes.append(body_np)

            # Separate shadow node so it can be hidden during Pass 2
            sh_np = blob_shadow(length, width, holder)
            sh_np.setY(0)
            self.shadow_nodes.append(sh_np)

            # Place obstacle on road geometry
            lat = road_spec.lane_lateral(obs.lane) + obs.lateral_m
            obs.x = road_spec.center_x(obs.y) + lat / road_spec.cos_theta(obs.y)
            obs.psi_rad = road_spec.heading(obs.y) + math.radians(obs.heading_deg)
            holder.setPos(obs.x, obs.y, 0.0)
            holder.setH(math.degrees(obs.psi_rad))
            self.obs_holders[obs.instance_id] = holder

        self.current_obstacles = obstacles
        self._set_rgb_mode()

    def _set_rgb_mode(self):
        self.base.setBackgroundColor(*self._bg_rgb, 1.0)
        self.sky.show()
        for sh in self.shadow_nodes:
            sh.show()
        self.render.clearColor()
        self.render.clearColorScale()
        self.render.clearTexture()
        self.render.clearTransparency()
        self.render.setLight(self._sun_np)
        self.render.setLight(self._amb_np)
        self.render.setFog(self._fog)
        for np_ in self.tagged_nodes:
            np_.clearColor()
            np_.clearColorScale()
            np_.clearLight()
            np_.clearTransparency()

    def _set_id_mode(self):
        self.base.setBackgroundColor(0.0, 0.0, 0.0, 1.0)
        self.sky.hide()
        for sh in self.shadow_nodes:
            sh.hide()
        self.render.clearLight()
        self.render.clearFog()
        self.render.setLightOff(100)
        self.render.setTextureOff(100)
        self.render.setColorScaleOff(100)
        self.render.setTransparency(TransparencyAttrib.M_none, 100)
        for np_ in self.tagged_nodes:
            r, g, b = np_.getPythonTag("id_rgb255")
            np_.setColor(r / 255.0, g / 255.0, b / 255.0, 1.0, 100)

    def _grab_frame_rgb(self) -> np.ndarray:
        self.base.graphicsEngine.renderFrame()
        self.base.graphicsEngine.renderFrame()
        pnm = PNMImage()
        if not self.base.win.getScreenshot(pnm):
            raise RuntimeError("Panda3D offscreen getScreenshot failed")
        return _pnm_to_rgb_numpy(pnm)

    def _project_amodal_box(self, obs: SimObstacleSpec) -> tuple[float, float, float, float] | None:
        """Project 3D bounding box surface points into 2D pixel space to estimate amodal area."""
        holder = self.obs_holders[obs.instance_id]
        cam = self.base.cam
        lens = self.base.camLens
        near = 0.20
        hl, hw, h = obs.length / 2, obs.width / 2, obs.height
        # Sample a dense 3x3x3 grid on the 3D bounding box so near-plane clipping stays accurate
        xs = (-hw, 0.0, hw)
        ys = (-hl, 0.0, hl)
        zs = (0.0, h * 0.5, h)
        pts_2d = []
        for lx in xs:
            for ly in ys:
                for lz in zs:
                    p_cam = cam.getRelativePoint(holder, LPoint3f(lx, ly, lz))
                    if p_cam.y < near:
                        continue
                    p2 = LPoint2f()
                    if lens.project(p_cam, p2):
                        px = (p2.x * 0.5 + 0.5) * self.width
                        py = (0.5 - p2.y * 0.5) * self.height
                        pts_2d.append((px, py))
        if len(pts_2d) < 2:
            return None
        xs_2d = [p[0] for p in pts_2d]
        ys_2d = [p[1] for p in pts_2d]
        x1 = max(0.0, min(xs_2d))
        y1 = max(0.0, min(ys_2d))
        x2 = min(float(self.width), max(xs_2d))
        y2 = min(float(self.height), max(ys_2d))
        if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
            return None
        return (x1, y1, x2, y2)

    def capture(self, ego_x: float, ego_y: float, ego_psi_rad: float, cam_cfg: dict) -> dict:
        """Render clean RGB + pixel-exact Ground Truth masks and 2D object labels."""
        self.ego.setPos(ego_x, ego_y, 0.0)
        self.ego.setH(math.degrees(ego_psi_rad))
        self.sky.setPos(ego_x, ego_y, 0.0)

        self.base.camera.setPos(*cam_cfg["pos"])
        self.base.camera.setHpr(cam_cfg["yaw_deg"], cam_cfg["pitch_deg"], cam_cfg["roll_deg"])
        self.base.camLens.setFov(cam_cfg["hfov_deg"])

        # Pass 1: Clean RGB
        self._set_rgb_mode()
        rgb = self._grab_frame_rgb()

        # Pass 2: Flat Color-ID
        self._set_id_mode()
        id_img = self._grab_frame_rgb()
        self._set_rgb_mode()

        # Decode masks from R, G, B channels
        r_ch = id_img[:, :, 0].astype(np.int16)
        g_ch = id_img[:, :, 1].astype(np.int16)
        b_ch = id_img[:, :, 2].astype(np.int16)

        inst_map = np.where(b_ch >= 2, np.rint(b_ch / 4.0).astype(np.int32), 0)
        no_obs = inst_map == 0

        road_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        road_mask[no_obs & (np.abs(r_ch - 100) <= 15)] = 1  # drivable_road (includes visible lane markings)
        road_mask[no_obs & (np.abs(r_ch - 200) <= 15)] = 2  # road_shoulder

        lane_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        lane_mask[no_obs & (np.abs(g_ch - 50) <= 15)] = 1   # lane_divider_dashed
        lane_mask[no_obs & (np.abs(g_ch - 100) <= 15)] = 2  # lane_divider_solid
        lane_mask[no_obs & (np.abs(g_ch - 150) <= 15)] = 3  # road_edge_solid
        lane_mask[no_obs & (np.abs(g_ch - 200) <= 15)] = 4  # road_edge_dashed

        # Extract visible 2D bounding boxes & occlusion ratios
        objects_out = []
        for obs in self.current_obstacles:
            vis_mask = inst_map == obs.instance_id
            vis_px = int(np.count_nonzero(vis_mask))
            if vis_px < 20:
                continue
            ys_idx, xs_idx = np.nonzero(vis_mask)
            x1, x2 = int(xs_idx.min()), int(xs_idx.max()) + 1
            y1, y2 = int(ys_idx.min()), int(ys_idx.max()) + 1
            bw, bh = x2 - x1, y2 - y1
            if bw < 4 or bh < 4:
                continue

            amodal = self._project_amodal_box(obs)
            vis_box_area = float(bw * bh)
            if amodal is not None:
                am_area = max(vis_box_area, (amodal[2] - amodal[0]) * (amodal[3] - amodal[1]))
                vis_ratio = min(1.0, vis_box_area / max(1.0, am_area))
            else:
                vis_ratio = 1.0

            if vis_ratio < 0.08:
                continue

            truncated = bool(x1 <= 1 or y1 <= 1 or x2 >= self.width - 1 or y2 >= self.height - 1)
            dist_m = float(math.hypot(obs.x - ego_x, obs.y - ego_y))
            meta_info = EXTENDED_KINDS[obs.kind]

            cx = ((x1 + x2) * 0.5) / self.width
            cy = ((y1 + y2) * 0.5) / self.height
            nw = bw / self.width
            nh = bh / self.height

            objects_out.append(
                {
                    "instance_id": obs.instance_id,
                    "class_id": meta_info["class_id"],
                    "class_name": obs.kind,
                    "group": meta_info["group"],
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "bbox_yolo": [round(cx, 6), round(cy, 6), round(nw, 6), round(nh, 6)],
                    "visible_pixels": vis_px,
                    "visibility_ratio": round(float(vis_ratio), 4),
                    "truncated": truncated,
                    "sim_distance_m": round(dist_m, 2),
                    "sim_is_moving": bool(obs.is_moving),
                }
            )

        return {
            "rgb": rgb,
            "id_raw": id_img,
            "road_mask": road_mask,
            "lane_mask": lane_mask,
            "objects": objects_out,
        }

    def destroy(self):
        try:
            self.base.destroy()
        except Exception:
            pass
