"""Procedural 3D content built with Panda3D geometry (original work of this project; see
assets/LICENSES.md). Vehicles are lofted bodies with glazing, bumpers, lamps, plates and
wheels; not single boxes. They are NOT photoscans: whether TriLiteNet detects them must be
verified through the real camera. Replacing them with licensed models is a manual step
(see assets/LICENSES.md); no external model loader is implemented yet.
"""
from __future__ import annotations

import math
import random

import numpy as np
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter,
                          NodePath, SamplerState, Texture, TransparencyAttrib, Vec3, Vec4)

PAINTS = {
    "white": (0.88, 0.88, 0.86), "silver": (0.62, 0.64, 0.66), "black": (0.06, 0.06, 0.07),
    "blue": (0.10, 0.18, 0.40), "red": (0.55, 0.06, 0.07), "grey": (0.33, 0.34, 0.36),
    "green": (0.10, 0.28, 0.20), "beige": (0.70, 0.64, 0.52),
}
GLASS = (0.05, 0.07, 0.09)
RUBBER = (0.03, 0.03, 0.035)
TAIL = (0.62, 0.02, 0.03)
PLATE = (0.93, 0.93, 0.88)


class Mesh:
    """Minimal flat-shaded triangle mesh builder with vertex colours."""

    def __init__(self, name="mesh"):
        self.name = name
        self.v, self.n, self.c, self.uv, self.tri = [], [], [], [], []

    def _add(self, p, nrm, col, uv=(0, 0)):
        self.v.append(p)
        self.n.append(nrm)
        self.c.append(col)
        self.uv.append(uv)
        return len(self.v) - 1

    def poly(self, pts, col, center_hint=None, uvs=None):
        """Add a planar convex polygon; normal flipped to point away from center_hint."""
        p = [Vec3(*q) for q in pts]
        nrm = (p[1] - p[0]).cross(p[2] - p[0])
        if nrm.length() < 1e-9:
            return
        nrm.normalize()
        if center_hint is not None:
            c = sum(p, Vec3(0)) / len(p)
            if nrm.dot(c - Vec3(*center_hint)) < 0:
                nrm = -nrm
                p = p[::-1]
                if uvs:
                    uvs = uvs[::-1]
        idx = [self._add(q, nrm, (*col, 1.0), uvs[i] if uvs else (0, 0)) for i, q in enumerate(p)]
        for i in range(1, len(idx) - 1):
            self.tri.append((idx[0], idx[i], idx[i + 1]))

    def box(self, x0, x1, y0, y1, z0, z1, col):
        c = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
        q = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        for f in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)):
            self.poly([q[i] for i in f], col, c)

    def loft(self, rings, colors, cap=True):
        """rings: list of point-lists (same length) along y. colors: per-edge colour list or fn(seg, edge)."""
        allp = [p for r in rings for p in r]
        c = tuple(sum(p[i] for p in allp) / len(allp) for i in range(3))
        k = len(rings[0])
        for s in range(len(rings) - 1):
            for e in range(k):
                a, b = rings[s][e], rings[s][(e + 1) % k]
                a2, b2 = rings[s + 1][e], rings[s + 1][(e + 1) % k]
                col = colors(s, e) if callable(colors) else colors[e]
                self.poly([a, b, b2, a2], col, c)
        if cap:
            for r in (rings[0], rings[-1]):
                self.poly(r, colors(0, 0) if callable(colors) else colors[0], c)

    def cylinder_x(self, cx, cy, cz, radius, width, col, n=18, hub=None):
        """Wheel axis along x."""
        x0, x1 = cx - width / 2, cx + width / 2
        ring0 = [(x0, cy + radius * math.cos(a), cz + radius * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
        ring1 = [(x1, y, z) for _, y, z in ring0]
        c = (cx, cy, cz)
        for i in range(n):
            j = (i + 1) % n
            self.poly([ring0[i], ring0[j], ring1[j], ring1[i]], col, c)
        side = (-1, 1)
        for sgn in side:
            xs = x0 if sgn < 0 else x1
            self.poly([(xs, y, z) for _, y, z in (ring0 if sgn < 0 else ring1)], col, c)
            if hub:
                r2 = radius * 0.55
                xo = xs + sgn * 0.004
                self.poly([(xo, cy + r2 * math.cos(a), cz + r2 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)],
                          hub, c)

    def disc_z(self, cx, cy, z, rx, ry, col, n=16):
        self.poly([(cx + rx * math.cos(a), cy + ry * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)],
                  col, (cx, cy, z - 1))

    def build(self, parent: NodePath | None = None) -> NodePath:
        fmt = GeomVertexFormat.get_v3n3c4t2()
        vd = GeomVertexData(self.name, fmt, Geom.UH_static)
        vd.setNumRows(len(self.v))
        wv, wn = GeomVertexWriter(vd, "vertex"), GeomVertexWriter(vd, "normal")
        wc, wt = GeomVertexWriter(vd, "color"), GeomVertexWriter(vd, "texcoord")
        for p, n, c, uv in zip(self.v, self.n, self.c, self.uv):
            wv.addData3(p)
            wn.addData3(n)
            wc.addData4(*c)
            wt.addData2(*uv)
        prim = GeomTriangles(Geom.UH_static)
        for a, b, c in self.tri:
            prim.addVertices(a, b, c)
        g = Geom(vd)
        g.addPrimitive(prim)
        node = GeomNode(self.name)
        node.addGeom(g)
        np_ = NodePath(node)
        if parent is not None:
            np_.reparentTo(parent)
        return np_


def _ring(y, zb, zs, zt, hwb, hws, hwt):
    return [(-hwb, y, zb), (hwb, y, zb), (hws, y, zs), (hwt, y, zt), (-hwt, y, zt), (-hws, y, zs)]


def make_car(paint="white", scale_len=1.0) -> NodePath:
    """Sedan. Origin = rear axle; y forward; rear bumper at y=-0.9, front at y=3.6."""
    col = PAINTS.get(paint, PAINTS["white"])
    m = Mesh("car")
    # lower body shell (paint), rear -> front
    prof = [  # y, zb, zs(beltline), zt(deck), hwb, hws, hwt
        (-0.90, 0.34, 0.60, 0.90, 0.80, 0.89, 0.80),
        (-0.80, 0.30, 0.62, 0.97, 0.84, 0.92, 0.84),
        (0.20, 0.28, 0.66, 1.00, 0.88, 0.92, 0.86),
        (1.30, 0.28, 0.68, 0.98, 0.89, 0.92, 0.86),
        (2.30, 0.28, 0.68, 0.93, 0.89, 0.92, 0.84),
        (3.20, 0.30, 0.62, 0.84, 0.84, 0.88, 0.78),
        (3.60, 0.34, 0.56, 0.68, 0.76, 0.82, 0.70),
    ]
    rings = [_ring(*p) for p in prof]
    m.loft(rings, lambda s, e: col if e not in (0,) else RUBBER)
    # lower bumper skirts (dark) rear / front
    m.box(-0.78, 0.78, -0.93, -0.84, 0.26, 0.52, (0.07, 0.07, 0.08))
    m.box(-0.74, 0.74, 3.55, 3.64, 0.26, 0.48, (0.07, 0.07, 0.08))
    # greenhouse
    cab = [  # y, zb, zt, hwb, hwt
        (0.15, 0.98, 1.02, 0.78, 0.74),
        (0.80, 1.00, 1.43, 0.78, 0.64),
        (1.55, 1.00, 1.45, 0.78, 0.64),
        (2.30, 0.96, 0.98, 0.78, 0.74),
    ]
    crings = [[(-hwb, y, zb), (hwb, y, zb), (hwt, y, zt), (-hwt, y, zt)] for y, zb, zt, hwb, hwt in cab]

    def ccol(s, e):
        if e in (1, 3):
            return GLASS          # side windows
        if e == 2:
            return GLASS if s in (0, 2) else col   # rear/front glass vs roof panel
        return col
    m.loft(crings, ccol)
    # pillars (C pillar) to break up the glass
    for sx in (-1, 1):
        m.box(sx * 0.62 - 0.03, sx * 0.62 + 0.03, 0.62, 0.92, 1.0, 1.43, col)
    # rear lamp clusters, plate, reflectors
    for sx in (-1, 1):
        m.box(sx * 0.80 - 0.15, sx * 0.80 + 0.15, -0.945, -0.90, 0.74, 0.90, TAIL)
        m.box(sx * 0.70 - 0.07, sx * 0.70 + 0.07, -0.95, -0.92, 0.45, 0.50, (0.55, 0.35, 0.05))
    m.box(-0.26, 0.26, -0.945, -0.92, 0.60, 0.74, PLATE)
    # exhaust
    m.box(0.45, 0.55, -0.95, -0.88, 0.30, 0.36, (0.12, 0.12, 0.12))
    # wheel arches (dark) and wheels
    for y in (0.0, 2.7):
        for sx in (-1, 1):
            m.cylinder_x(sx * 0.80, y, 0.32, 0.32, 0.22, RUBBER, hub=(0.55, 0.56, 0.58))
    root = m.build()
    return _finish(root)


def make_truck(paint="white") -> NodePath:
    """Box truck: cab + cargo body, ICC bar, mud flaps, rear doors. y forward; rear at -0.9 ... front at +7.7."""
    col = PAINTS.get(paint, PAINTS["white"])
    m = Mesh("truck")
    # chassis rails
    m.box(-0.55, 0.55, -0.7, 7.4, 0.55, 0.80, (0.08, 0.08, 0.08))
    # cargo body (slightly rounded vertical edges via chamfered cross-section)
    body = [
        _ring(-0.90, 0.95, 1.2, 3.30, 1.20, 1.25, 1.20),
        _ring(-0.85, 0.90, 1.2, 3.38, 1.22, 1.25, 1.22),
        _ring(4.80, 0.90, 1.2, 3.38, 1.22, 1.25, 1.22),
        _ring(4.85, 0.95, 1.2, 3.30, 1.20, 1.25, 1.20),
    ]
    m.loft(body, lambda s, e: col if e != 0 else (0.09, 0.09, 0.09))
    # rear doors seams and handles
    m.box(-0.015, 0.015, -0.93, -0.90, 1.0, 3.25, (0.12, 0.12, 0.12))
    for sx in (-1, 1):
        m.box(sx * 0.35 - 0.04, sx * 0.35 + 0.04, -0.95, -0.92, 1.9, 2.5, (0.25, 0.25, 0.27))
    # rear lamps
    for sx in (-1, 1):
        m.box(sx * 1.05 - 0.10, sx * 1.05 + 0.10, -0.95, -0.90, 1.05, 1.45, TAIL)
    # reflective stripe
    m.box(-1.15, 1.15, -0.935, -0.90, 0.98, 1.06, (0.85, 0.15, 0.12))
    # plate
    m.box(-0.26, 0.26, -0.96, -0.93, 1.55, 1.69, PLATE)
    # ICC bumper, mud flaps
    m.box(-1.05, 1.05, -1.20, -1.05, 0.50, 0.68, (0.12, 0.12, 0.12))
    for sx in (-1, 1):
        m.box(sx * 0.9 - 0.18, sx * 0.9 + 0.18, -0.55, -0.52, 0.30, 0.70, RUBBER)
    # cab
    cab = [
        [(-1.08, 5.05, 0.9), (1.08, 5.05, 0.9), (1.10, 5.05, 2.55), (-1.10, 5.05, 2.55)],
        [(-1.10, 5.30, 0.9), (1.10, 5.30, 0.9), (1.10, 5.30, 3.0), (-1.10, 5.30, 3.0)],
        [(-1.10, 6.70, 0.9), (1.10, 6.70, 0.9), (1.10, 6.70, 3.0), (-1.10, 6.70, 3.0)],
        [(-1.05, 7.70, 0.9), (1.05, 7.70, 0.9), (1.05, 7.70, 2.1), (-1.05, 7.70, 2.1)],
    ]
    m.loft(cab, lambda s, e: (GLASS if (s == 2 and e == 2) else col))
    m.box(-0.92, 0.92, 7.68, 7.74, 1.4, 2.05, GLASS)     # windscreen
    # wheels (dual rear)
    for y in (0.6, 1.8, 6.7):
        for sx in (-1, 1):
            m.cylinder_x(sx * 1.05, y, 0.50, 0.50, 0.30, RUBBER, hub=(0.5, 0.5, 0.52))
            if y < 3:
                m.cylinder_x(sx * 0.72, y, 0.50, 0.50, 0.28, RUBBER, hub=(0.5, 0.5, 0.52))
    return _finish(m.build())


def _finish(np_: NodePath) -> NodePath:
    np_.setTwoSided(False)
    return np_


def blob_shadow(length: float, width: float, parent: NodePath) -> NodePath:
    m = Mesh("shadow")
    n = 20
    pts = [(width / 2 * 1.15 * math.cos(a), length / 2 * 1.08 * math.sin(a), 0.015) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    m.poly(pts, (0, 0, 0), (0, 0, -1))
    for i in range(len(m.c)):
        m.c[i] = (0, 0, 0, 0.38)
    np_ = m.build(parent)
    np_.setTransparency(TransparencyAttrib.M_alpha)
    np_.setLightOff()
    np_.setDepthWrite(False)
    np_.setBin("fixed", 5)
    return np_


# ------------------------------------------------------------------ road
def asphalt_texture(size=512, seed=7) -> Texture:
    rng = np.random.default_rng(seed)

    def blur(a, sigma):
        f = np.fft.fft2(a)
        ky = np.fft.fftfreq(a.shape[0])[:, None]
        kx = np.fft.fftfreq(a.shape[1])[None, :]
        g = np.exp(-2 * (math.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))
        return np.real(np.fft.ifft2(f * g))

    n1 = rng.normal(size=(size, size))
    fine = n1
    mid = blur(rng.normal(size=(size, size)), 3) * 6
    coarse = blur(rng.normal(size=(size, size)), 24) * 40
    base = 0.30 + 0.05 * fine + 0.05 * mid + 0.06 * coarse
    speck = (rng.random((size, size)) > 0.985) * rng.uniform(0.15, 0.35, (size, size))
    base = np.clip(base + speck, 0.12, 0.6)
    rgb = np.stack([base * 1.0, base * 1.0, base * 1.04], axis=-1)
    arr = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    bgr = np.ascontiguousarray(arr[:, :, ::-1])
    tex = Texture("asphalt")
    tex.setup2dTexture(size, size, Texture.T_unsigned_byte, Texture.F_rgb)
    tex.setRamImage(bgr.tobytes())
    tex.setWrapU(SamplerState.WM_repeat)
    tex.setWrapV(SamplerState.WM_repeat)
    tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
    tex.setMagfilter(SamplerState.FT_linear)
    tex.setAnisotropicDegree(8)
    return tex


MARKINGS_DEFAULT = {"edge_width_m": 0.15, "lane_width_m": 0.15, "brightness": 0.93,
                    "lane_style": "dashed", "edge_style": "solid", "dash_m": 3.0, "gap_m": 6.0}


def make_road(road, parent: NodePath, seed=0, dash=None, gap=None, marks=None) -> NodePath:
    """Asphalt, shoulders, markings, guardrails, grass, trees. Geometry from y=-60 to length.

    The road follows road.center_x(y) (straight unless road.curve is set); every lateral offset w is
    placed at x = center_x(y) + w / cos(theta) so it matches World.lateral()."""
    mk_cfg = {**MARKINGS_DEFAULT, **(marks or {})}
    dash = float(mk_cfg["dash_m"] if dash is None else dash)
    gap = float(mk_cfg["gap_m"] if gap is None else gap)
    root = parent.attachNewNode("road")
    y0, y1 = -60.0, road.length + 150.0
    hw, sh = road.half_width, road.shoulder
    tile = 5.0

    def X(w, y):
        return road.center_x(y) + w / road.cos_theta(y)

    # sample positions: coarse on straights, fine on the bend
    ys = {y0, y1}
    if road.curve:
        cs, cl, _ = road.curve
        a = max(y0, cs - 4.0)
        while a < min(y1, cs + cl + 4.0):
            ys.add(a)
            a += 4.0
    ys = sorted(ys)

    def strip(mesh, wa, wb, z, col, uv=True, hint=(0, 0, -1)):
        for ya, yb in zip(ys, ys[1:]):
            pts = [(X(wa, ya), ya, z), (X(wb, ya), ya, z), (X(wb, yb), yb, z), (X(wa, yb), yb, z)]
            uvs = [(wa / tile, ya / tile), (wb / tile, ya / tile), (wb / tile, yb / tile), (wa / tile, yb / tile)] if uv else None
            mesh.poly(pts, col, hint, uvs)

    def textured_strip(wa, wb, tint, name, zlift=0.0):
        m = Mesh(name)
        strip(m, wa, wb, zlift, tint)
        return m.build(root)

    asphalt = textured_strip(-hw, hw, (1.0, 1.0, 1.0), "lanes")
    asphalt.setTexture(asphalt_texture(), 1)
    for s in (-1, 1):
        wa, wb = (hw, hw + sh) if s > 0 else (-hw - sh, -hw)
        n = textured_strip(wa, wb, (1.25, 1.22, 1.15), "shoulder", 0.002)
        n.setTexture(asphalt_texture(seed=11), 1)
    # grass
    g = Mesh("grass")
    gx = 400.0
    for wa, wb in ((hw + sh, hw + sh + gx), (-hw - sh - gx, -hw - sh)):
        strip(g, wa, wb, -0.03, (0.20, 0.30, 0.13), uv=False)
    g.build(root)
    # markings
    mk = Mesh("marks")
    b = float(mk_cfg["brightness"])
    white = (b, b, b * 0.97)
    gapr = road.marking_gap

    def seg_ok(a, b):
        return not (gapr and not (b < gapr[0] or a > gapr[1]))

    def line(wc, a, b, w):
        if not seg_ok(a, b):
            return
        n = max(1, int(math.ceil((b - a) / 4.0)))
        for i in range(n):
            ya, yb = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
            mk.poly([(X(wc - w / 2, ya), ya, 0.012), (X(wc + w / 2, ya), ya, 0.012),
                     (X(wc + w / 2, yb), yb, 0.012), (X(wc - w / 2, yb), yb, 0.012)], white, (0, 0, -1))
    ew, lw = float(mk_cfg["edge_width_m"]), float(mk_cfg["lane_width_m"])

    def run(wc, w, style):
        if style == "solid":
            y = y0
            while y < y1:
                line(wc, y, min(y + 25.0, y1), w)
                y += 25.0
        else:
            y = math.floor(y0 / (dash + gap)) * (dash + gap)
            while y < y1:
                line(wc, y, y + dash, w)
                y += dash + gap
    for wc in (-hw + 0.1 + ew / 2, hw - 0.1 - ew / 2):
        run(wc, ew, mk_cfg["edge_style"])
    for i in range(1, road.lanes):
        run(-hw + i * road.lane_width, lw, mk_cfg["lane_style"])
    marks = mk.build(root)
    marks.setDepthOffset(1)
    # guardrails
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
            for z0, z1 in ((0.50, 0.72),):
                quad = [(xa, y, z0), (xb, yb, z0), (xb, yb, z1), (xa, y, z1)]
                for side in (-1, 1):
                    gr.poly(quad, (0.62, 0.64, 0.66), ((xa + xb) / 2 + side * 5.0, (y + yb) / 2, (z0 + z1) / 2))
            y = yb
    gr.build(root)
    # trees
    rng = random.Random(seed + 99)
    tr = Mesh("trees")
    y = 8.0
    while y < road.length + 120:
        for s in (-1, 1):
            if rng.random() < 0.55:
                x = X(s * (hw + sh + rng.uniform(5.0, 28.0)), y)
                h = rng.uniform(4.0, 8.5)
                r = h * rng.uniform(0.28, 0.40)
                tr.box(x - 0.18, x + 0.18, y - 0.18, y + 0.18, 0, h * 0.45, (0.26, 0.18, 0.10))
                shade = rng.uniform(0.7, 1.15)
                for k, (zr, rr) in enumerate(((h * 0.45, r), (h * 0.65, r * 0.82), (h * 0.85, r * 0.55))):
                    n = 9
                    ring = [(x + rr * math.cos(a), y + rr * math.sin(a), zr) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
                    top = (x, y, zr + h * 0.28)
                    cc = (0.10 * shade, 0.27 * shade, 0.10 * shade)
                    for i in range(n):
                        tr.poly([ring[i], ring[(i + 1) % n], top], cc, (x, y, zr - 1))
        y += rng.uniform(14.0, 30.0)
    tr.build(root)
    return root


def make_sky(parent: NodePath) -> NodePath:
    """Vertex-coloured sky dome (horizon haze -> zenith blue), unlit."""
    fmt = GeomVertexFormat.get_v3c4()
    vd = GeomVertexData("sky", fmt, Geom.UH_static)
    wv, wc = GeomVertexWriter(vd, "vertex"), GeomVertexWriter(vd, "color")
    rings, segs, R = 16, 32, 3500.0
    for i in range(rings + 1):
        el = math.pi / 2 * i / rings - 0.12     # a bit below horizon
        for j in range(segs):
            az = 2 * math.pi * j / segs
            wv.addData3(R * math.cos(el) * math.cos(az), R * math.cos(el) * math.sin(az), R * math.sin(el))
            t = max(0.0, min(1.0, (el + 0.12) / 1.2)) ** 0.6
            c = (0.80 + (0.36 - 0.80) * t, 0.88 + (0.60 - 0.88) * t, 0.96 + (0.90 - 0.96) * t, 1)
            wc.addData4(*c)
    prim = GeomTriangles(Geom.UH_static)
    for i in range(rings):
        for j in range(segs):
            a, b = i * segs + j, i * segs + (j + 1) % segs
            c, d = (i + 1) * segs + j, (i + 1) * segs + (j + 1) % segs
            prim.addVertices(a, c, b)
            prim.addVertices(b, c, d)
            prim.addVertices(a, b, c)   # both windings: visible from inside regardless of culling
            prim.addVertices(b, d, c)
    g = Geom(vd)
    g.addPrimitive(prim)
    node = GeomNode("sky")
    node.addGeom(g)
    np_ = parent.attachNewNode(node)
    np_.setLightOff()
    np_.setBin("background", 0)
    np_.setDepthWrite(False)
    np_.setTwoSided(True)
    return np_
