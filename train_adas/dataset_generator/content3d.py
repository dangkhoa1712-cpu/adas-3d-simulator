"""Extended procedural 3D assets and labeled road builder for ADAS Dataset Generator.

Reuses `adas3d.models3d` without modifying any file in `Test_adas_3D`.
Separates road markings and surfaces into semantic sub-nodes so Dual-Pass rendering
can extract pixel-exact Ground Truth masks for road, lane types, and object instances.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
from panda3d.core import NodePath, SamplerState, Texture

# Import original Test_adas_3D modules read-only
TEST3D_ROOT = Path(__file__).resolve().parents[2] / "Test_adas_3D"
if str(TEST3D_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST3D_ROOT))

from adas3d import models3d  # noqa: E402
from adas3d.models3d import Mesh, PAINTS, blob_shadow, make_car, make_sky, make_truck  # noqa: E402

# Flat Color-ID encoding (R=Road, G=Lane, B=Instance*4)
# Separated by >= 50 levels in R/G and 4 levels in B to remain immune to +-1 rounding.
ID_COLOR_OFFROAD = (0, 0, 0)
ID_COLOR_DRIVABLE = (100, 0, 0)         # road_mask = 1
ID_COLOR_SHOULDER = (200, 0, 0)         # road_mask = 2
ID_COLOR_LANE_DIV_DASHED = (100, 50, 0) # road_mask = 1, lane_mask = 1
ID_COLOR_LANE_DIV_SOLID = (100, 100, 0) # road_mask = 1, lane_mask = 2
ID_COLOR_EDGE_SOLID = (100, 150, 0)     # road_mask = 1, lane_mask = 3
ID_COLOR_EDGE_DASHED = (100, 200, 0)    # road_mask = 1, lane_mask = 4

EXTENDED_KINDS = {
    "car": {"class_id": 0, "group": "vehicle", "length": 4.5, "width": 1.8, "height": 1.45},
    "truck": {"class_id": 1, "group": "vehicle", "length": 8.6, "width": 2.5, "height": 3.30},
    "cone": {"class_id": 2, "group": "obstacle", "length": 0.48, "width": 0.48, "height": 0.78},
    "barrier": {"class_id": 3, "group": "obstacle", "length": 0.60, "width": 1.45, "height": 0.95},
}


def tag_id_color(np_: NodePath, rgb_255: tuple[int, int, int]) -> NodePath:
    """Attach exact 8-bit flat ID color tag to a NodePath for Pass 2 segmentation."""
    np_.setPythonTag("id_rgb255", rgb_255)
    return np_


def make_cone(scale: float = 1.0) -> NodePath:
    """Procedural orange traffic cone with white reflective collar and black rubber base."""
    m = Mesh("cone")
    bw = 0.24 * scale
    # Rubber base
    m.box(-bw, bw, -bw, bw, 0.0, 0.045 * scale, (0.06, 0.06, 0.07))
    orange = (0.92, 0.30, 0.04)
    white = (0.92, 0.92, 0.90)
    n = 14
    bands = [
        (0.045, 0.30, 0.17, 0.115, orange),
        (0.30, 0.46, 0.115, 0.085, white),
        (0.46, 0.56, 0.085, 0.066, orange),
        (0.56, 0.66, 0.066, 0.048, white),
        (0.66, 0.78, 0.048, 0.026, orange),
    ]
    for z0, z1, r0, r1, col in bands:
        z0, z1, r0, r1 = z0 * scale, z1 * scale, r0 * scale, r1 * scale
        ring0 = [(r0 * math.cos(a), r0 * math.sin(a), z0) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
        ring1 = [(r1 * math.cos(a), r1 * math.sin(a), z1) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
        for i in range(n):
            j = (i + 1) % n
            m.poly([ring0[i], ring0[j], ring1[j], ring1[i]], col, (0, 0, (z0 + z1) / 2))
    top_r = 0.026 * scale
    top_z = 0.78 * scale
    m.disc_z(0, 0, top_z, top_r, top_r, orange, n=n)
    np_ = m.build()
    np_.setTwoSided(False)
    return np_


def make_barrier(variant: str = "striped", width: float = 1.45, length: float = 0.60, height: float = 0.95) -> NodePath:
    """Procedural road barrier / static obstacle block (red-white jersey, yellow-black, or crate)."""
    m = Mesh("barrier")
    hw, hl = width / 2, length / 2
    if variant == "crate":
        col = (0.46, 0.33, 0.18)
        m.box(-hw, hw, -hl, hl, 0.0, height, col)
        # Darker frame trims
        trim = (0.28, 0.20, 0.10)
        m.box(-hw - 0.01, hw + 0.01, -hl - 0.01, hl + 0.01, height * 0.46, height * 0.54, trim)
    else:
        c1 = (0.82, 0.10, 0.08) if variant == "striped" else (0.86, 0.68, 0.05)
        c2 = (0.92, 0.92, 0.90) if variant == "striped" else (0.10, 0.10, 0.12)
        # Lower concrete/jersey base
        m.box(-hw, hw, -hl, hl, 0.0, height * 0.35, (0.50, 0.51, 0.52))
        # Upper striped rail / body
        stripes = 6
        sw = width / stripes
        for i in range(stripes):
            xa = -hw + i * sw
            xb = xa + sw
            m.box(xa, xb, -hl * 0.75, hl * 0.75, height * 0.35, height, c1 if i % 2 == 0 else c2)
        # Support legs
        for sx in (-0.75, 0.75):
            m.box(sx * hw - 0.06, sx * hw + 0.06, -hl, hl, 0.0, height * 0.4, (0.25, 0.25, 0.27))
    np_ = m.build()
    np_.setTwoSided(False)
    return np_


def make_obstacle_node(kind: str, color_name: str, rng: random.Random) -> tuple[NodePath, float, float, float]:
    """Create 3D obstacle NodePath and return (node, length, width, height)."""
    if kind == "car":
        scale_l = rng.uniform(0.94, 1.06)
        node = make_car(color_name, scale_len=scale_l)
        # Center on obstacle centroid (make_car origin is rear axle at y=0, rear=-0.9, front=3.6)
        length, width, height = 4.5, 1.8, 1.45
        node.setY(-(length / 2 - 0.9))
        return node, length, width, height
    if kind == "truck":
        node = make_truck(color_name)
        length, width, height = 8.6, 2.5, 3.30
        node.setY(-(length / 2 - 0.9))
        return node, length, width, height
    if kind == "cone":
        sc = rng.uniform(0.85, 1.20)
        node = make_cone(scale=sc)
        return node, 0.48 * sc, 0.48 * sc, 0.78 * sc
    if kind == "barrier":
        variant = rng.choice(["striped", "yellow_black", "crate"])
        w = rng.uniform(0.90, 1.65) if variant != "crate" else rng.uniform(0.65, 1.15)
        l = rng.uniform(0.45, 0.70) if variant != "crate" else rng.uniform(0.65, 1.10)
        h = rng.uniform(0.75, 1.05)
        node = make_barrier(variant=variant, width=w, length=l, height=h)
        return node, l, w, h
    raise ValueError(f"Unsupported obstacle kind: {kind}")


def make_randomized_asphalt_texture(
    size: int = 512,
    seed: int = 7,
    base_level: float = 0.28,
    cast_shadows: bool = False,
) -> Texture:
    """Procedural asphalt texture with controlled brightness, tire wear, and optional shadow bands."""
    rng = np.random.default_rng(seed)

    def blur(a, sigma):
        f = np.fft.fft2(a)
        ky = np.fft.fftfreq(a.shape[0])[:, None]
        kx = np.fft.fftfreq(a.shape[1])[None, :]
        g = np.exp(-2 * (math.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))
        return np.real(np.fft.ifft2(f * g))

    fine = rng.normal(size=(size, size))
    mid = blur(rng.normal(size=(size, size)), 3) * 6
    coarse = blur(rng.normal(size=(size, size)), 22) * 38
    base = base_level + 0.045 * fine + 0.045 * mid + 0.055 * coarse
    speck = (rng.random((size, size)) > 0.985) * rng.uniform(0.10, 0.30, (size, size))
    base = base + speck

    if cast_shadows:
        # Diagonal soft tree/pole shadow bands across the road texture
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        angle = rng.uniform(0.3, 1.2) * (1 if rng.random() < 0.5 else -1)
        freq = rng.integers(1, 4)
        proj = xx * math.cos(angle) + yy * math.sin(angle)
        band = 0.5 + 0.5 * np.sin(2 * math.pi * freq * proj + rng.uniform(0, 6.28))
        shadow_mask = np.clip((band - 0.55) * 6.0, 0.0, 1.0)
        atten = 1.0 - rng.uniform(0.28, 0.52) * shadow_mask
        base = base * atten

    base = np.clip(base, 0.06, 0.72)
    tint_r = rng.uniform(0.96, 1.04)
    tint_b = rng.uniform(0.98, 1.07)
    rgb = np.stack([base * tint_r, base * 1.0, base * tint_b], axis=-1)
    arr = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    bgr = np.ascontiguousarray(arr[:, :, ::-1])

    tex = Texture(f"asphalt_{seed}")
    tex.setup2dTexture(size, size, Texture.T_unsigned_byte, Texture.F_rgb)
    tex.setRamImage(bgr.tobytes())
    tex.setWrapU(SamplerState.WM_repeat)
    tex.setWrapV(SamplerState.WM_repeat)
    tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
    tex.setMagfilter(SamplerState.FT_linear)
    tex.setAnisotropicDegree(8)
    return tex


def build_labeled_road(
    road,
    parent: NodePath,
    seed: int = 0,
    marks_cfg: dict | None = None,
    asphalt_base: float = 0.28,
    cast_shadows: bool = False,
) -> tuple[NodePath, list[NodePath]]:
    """Build 3D road matching `Test_adas_3D` geometry while tagging sub-nodes with exact semantic IDs.

    Returns:
        (road_root, tagged_nodes_list)
    """
    mk = {
        "edge_width_m": 0.15,
        "lane_width_m": 0.15,
        "brightness": 0.90,
        "divider_styles": None,  # Optional per-divider list of "dashed" | "solid"
        "lane_style": "dashed",
        "edge_style": "solid",
        "dash_m": 3.0,
        "gap_m": 6.0,
        **(marks_cfg or {}),
    }
    dash = float(mk["dash_m"])
    gap = float(mk["gap_m"])
    root = parent.attachNewNode("road")
    tagged: list[NodePath] = []

    y0, y1 = -60.0, road.length + 150.0
    hw, sh = road.half_width, road.shoulder
    tile = 5.0

    def X(w, y):
        return road.center_x(y) + w / road.cos_theta(y)

    ys = {y0, y1}
    if road.curve:
        cs, cl, _ = road.curve
        a = max(y0, cs - 4.0)
        while a < min(y1, cs + cl + 4.0):
            ys.add(a)
            a += 3.0
    else:
        # Regular longitudinal subdivisions for smoother lighting/fog
        a = y0
        while a < y1:
            ys.add(a)
            a += 25.0
    ys = sorted(ys)

    def strip(mesh: Mesh, wa: float, wb: float, z: float, col, uv=True, hint=(0, 0, -1)):
        for ya, yb in zip(ys, ys[1:]):
            pts = [(X(wa, ya), ya, z), (X(wb, ya), ya, z), (X(wb, yb), yb, z), (X(wa, yb), yb, z)]
            uvs = [(wa / tile, ya / tile), (wb / tile, ya / tile), (wb / tile, yb / tile), (wa / tile, yb / tile)] if uv else None
            mesh.poly(pts, col, hint, uvs)

    # 1. Drivable asphalt surface (inside road edges)
    m_asphalt = Mesh("asphalt_drivable")
    strip(m_asphalt, -hw, hw, 0.0, (1.0, 1.0, 1.0))
    np_asphalt = m_asphalt.build(root)
    np_asphalt.setTexture(
        make_randomized_asphalt_texture(seed=seed + 3, base_level=asphalt_base, cast_shadows=cast_shadows), 1
    )
    tagged.append(tag_id_color(np_asphalt, ID_COLOR_DRIVABLE))

    # 2. Road shoulders (outside road edges)
    sh_tex = make_randomized_asphalt_texture(seed=seed + 11, base_level=min(0.55, asphalt_base * 1.15), cast_shadows=False)
    for s in (-1, 1):
        wa, wb = (hw, hw + sh) if s > 0 else (-hw - sh, -hw)
        m_sh = Mesh("shoulder")
        strip(m_sh, wa, wb, 0.002, (1.18, 1.15, 1.08))
        np_sh = m_sh.build(root)
        np_sh.setTexture(sh_tex, 1)
        tagged.append(tag_id_color(np_sh, ID_COLOR_SHOULDER))

    # 3. Grass off-road
    rng = random.Random(seed + 55)
    grass_col = (
        rng.uniform(0.14, 0.26),
        rng.uniform(0.24, 0.36),
        rng.uniform(0.09, 0.17),
    )
    m_grass = Mesh("grass")
    gx = 400.0
    for wa, wb in ((hw + sh, hw + sh + gx), (-hw - sh - gx, -hw - sh)):
        strip(m_grass, wa, wb, -0.03, grass_col, uv=False)
    tagged.append(tag_id_color(m_grass.build(root), ID_COLOR_OFFROAD))

    # 4. Lane & Edge Markings (separated into 4 semantic meshes)
    b = float(mk["brightness"])
    white = (b, b, b * 0.96)
    gapr = road.marking_gap

    def seg_ok(a, b_y):
        return not (gapr and not (b_y < gapr[0] or a > gapr[1]))

    def add_line(target_mesh: Mesh, wc: float, a: float, b_y: float, w: float):
        if not seg_ok(a, b_y):
            return
        n = max(1, int(math.ceil((b_y - a) / 3.5)))
        for i in range(n):
            ya, yb = a + (b_y - a) * i / n, a + (b_y - a) * (i + 1) / n
            target_mesh.poly(
                [
                    (X(wc - w / 2, ya), ya, 0.012),
                    (X(wc + w / 2, ya), ya, 0.012),
                    (X(wc + w / 2, yb), yb, 0.012),
                    (X(wc - w / 2, yb), yb, 0.012),
                ],
                white,
                (0, 0, -1),
            )

    def populate_line_run(target_mesh: Mesh, wc: float, w: float, style: str):
        if style == "solid":
            y = y0
            while y < y1:
                add_line(target_mesh, wc, y, min(y + 24.0, y1), w)
                y += 24.0
        else:
            period = dash + gap
            y = math.floor(y0 / period) * period
            while y < y1:
                add_line(target_mesh, wc, y, y + dash, w)
                y += period

    ew, lw = float(mk["edge_width_m"]), float(mk["lane_width_m"])
    meshes_marks = {
        "div_dashed": (Mesh("mark_div_dashed"), ID_COLOR_LANE_DIV_DASHED),
        "div_solid": (Mesh("mark_div_solid"), ID_COLOR_LANE_DIV_SOLID),
        "edge_solid": (Mesh("mark_edge_solid"), ID_COLOR_EDGE_SOLID),
        "edge_dashed": (Mesh("mark_edge_dashed"), ID_COLOR_EDGE_DASHED),
    }

    edge_style = mk["edge_style"]
    edge_key = "edge_solid" if edge_style == "solid" else "edge_dashed"
    for wc in (-hw + 0.1 + ew / 2, hw - 0.1 - ew / 2):
        populate_line_run(meshes_marks[edge_key][0], wc, ew, edge_style)

    div_styles = mk.get("divider_styles")
    for i in range(1, road.lanes):
        st = div_styles[i - 1] if (div_styles and i - 1 < len(div_styles)) else mk["lane_style"]
        div_key = "div_solid" if st == "solid" else "div_dashed"
        populate_line_run(meshes_marks[div_key][0], -hw + i * road.lane_width, lw, st)

    for m_obj, id_col in meshes_marks.values():
        if m_obj.tri:
            np_mk = m_obj.build(root)
            np_mk.setDepthOffset(1)
            tagged.append(tag_id_color(np_mk, id_col))

    # 5. Guardrails & Trees (off-road background context)
    gr = Mesh("guardrail")
    for s in (-1, 1):
        wc = s * (hw + sh + 0.6)
        y = 0.0
        while y < road.length + 100:
            x = X(wc, y)
            gr.box(x - 0.04, x + 0.04, y - 0.05, y + 0.05, 0.0, 0.75, (0.45, 0.46, 0.47))
            y += 4.0
        y = 0.0
        while y < road.length + 100:
            yb = min(y + 4.0, road.length + 100)
            xa, xb = X(wc, y), X(wc, yb)
            quad = [(xa, y, 0.50), (xb, yb, 0.50), (xb, yb, 0.72), (xa, y, 0.72)]
            for side in (-1, 1):
                gr.poly(quad, (0.62, 0.64, 0.66), ((xa + xb) / 2 + side * 5.0, (y + yb) / 2, 0.61))
            y = yb
    tagged.append(tag_id_color(gr.build(root), ID_COLOR_OFFROAD))

    rng_tr = random.Random(seed + 99)
    tr = Mesh("trees")
    y = 8.0
    while y < road.length + 120:
        for s in (-1, 1):
            if rng_tr.random() < 0.55:
                x = X(s * (hw + sh + rng_tr.uniform(5.0, 28.0)), y)
                h = rng_tr.uniform(4.0, 8.5)
                r = h * rng_tr.uniform(0.28, 0.40)
                tr.box(x - 0.18, x + 0.18, y - 0.18, y + 0.18, 0, h * 0.45, (0.26, 0.18, 0.10))
                shade = rng_tr.uniform(0.7, 1.15)
                for zr, rr in ((h * 0.45, r), (h * 0.65, r * 0.82), (h * 0.85, r * 0.55)):
                    n = 9
                    ring = [(x + rr * math.cos(a), y + rr * math.sin(a), zr) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
                    top = (x, y, zr + h * 0.28)
                    cc = (0.10 * shade, 0.27 * shade, 0.10 * shade)
                    for i in range(n):
                        tr.poly([ring[i], ring[(i + 1) % n], top], cc, (x, y, zr - 1))
        y += rng_tr.uniform(14.0, 30.0)
    tagged.append(tag_id_color(tr.build(root), ID_COLOR_OFFROAD))

    return root, tagged
