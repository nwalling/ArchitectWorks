"""The site round the building, for previews: graded ground, terrain, sky,
sun and planting. Runs inside Blender (bpy). Nothing here is exported to
the Unreal FBX set; Unreal builds its own landscape later.

The ground is a height field on a rectilinear grid: fine near the
building, coarse out to the far hills. Inside the building's outline it
drops away under the floors; on the pad round it it sits at finished grade;
beyond, it eases into invented rolling ground that falls the way the
drawings' grade lines do, rising to hills on the horizon -- or, with
real terrain (``source: usgs``), into the surveyed ground round the
site, coloured by its aerial photograph, with the sea at sea level and the
plants where the photograph shows them.
"""

from __future__ import annotations

import json
import math
import os
import zlib

import bpy
import numpy as np
from mathutils import Vector

SITE = "SITE"
LAST_TERRAIN = None  # the terrain last built, for the cameras


def _smoothstep(a: float, b: float, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _seg_distance(px, py, rings) -> np.ndarray:
    """Distance from points to the outline, negative inside it."""
    d = np.full(px.shape, np.inf)
    inside = np.zeros(px.shape, bool)
    for ring in rings:
        r = np.asarray(ring, float)
        a, b = r[:-1], r[1:]
        for (ax, ay), (bx, by) in zip(a, b):
            ex, ey = bx - ax, by - ay
            L2 = ex * ex + ey * ey or 1e-12
            t = np.clip(((px - ax) * ex + (py - ay) * ey) / L2, 0, 1)
            d = np.minimum(d, np.hypot(px - (ax + t * ex), py - (ay + t * ey)))
            crosses = ((ay > py) != (by > py)) & (px < (bx - ax) * (py - ay) / ((by - ay) or 1e-12) + ax)
            inside ^= crosses
    return np.where(inside, -d, d)


class Terrain:
    def __init__(self, site: dict) -> None:
        t = site["terrain"]
        self.site, self.t = site, t
        pts = np.concatenate([np.asarray(r, float) for r in site["outline"]])
        self.cx, self.cy = pts[:, 0].mean(), pts[:, 1].mean()
        self.R0 = float(np.hypot(pts[:, 0] - self.cx, pts[:, 1] - self.cy).max())
        rng = np.random.default_rng(t["seed"])
        lam = t["wavelength_m"]
        self.waves = []
        for k in range(7):
            ang = rng.uniform(0, 2 * math.pi)
            wl = lam * rng.uniform(0.45, 1.6)
            self.waves.append((math.cos(ang) * 2 * math.pi / wl, math.sin(ang) * 2 * math.pi / wl, rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.0)))
        self.amp = sum(w[3] for w in self.waves)
        self.hill_waves = []
        for k in range(5):
            ang = rng.uniform(0, 2 * math.pi)
            wl = rng.uniform(250.0, 700.0)
            self.hill_waves.append((math.cos(ang) * 2 * math.pi / wl, math.sin(ang) * 2 * math.pi / wl, rng.uniform(0, 2 * math.pi)))

    def height(self, X, Y, d=None):
        t, s = self.t, self.site
        if d is None:
            d = _seg_distance(X, Y, s["outline"])
        dx, dy = X - self.cx, Y - self.cy
        fall = t["fall"]
        base = -t["grade"] * (dx * fall[0] + dy * fall[1])
        noise = sum(a * np.sin(kx * X + ky * Y + ph) for kx, ky, ph, a in self.waves) / self.amp * t["relief_m"]
        r = np.hypot(dx, dy)
        E = t["extent_m"]
        hills = t["hills_m"] * _smoothstep(0.7 * E, 2.2 * E, r) * (0.6 + 0.4 * sum(np.sin(kx * X + ky * Y + ph) for kx, ky, ph in self.hill_waves) / len(self.hill_waves))
        w = _smoothstep(t["pad_m"], t["pad_m"] + t["blend_m"], d)
        z = s["grade_m"] + w * (base + noise + hills)
        # under the floors (and the sunken music room) the ground drops away;
        # the outline is 0.3 m outside the footprints, so the drop starts
        # 0.3 m inside them (nearer the edge at a sunken floor: see under())
        # and the slope down stays hidden under the floors
        return np.where(self.under(X, Y, d), s["grade_m"] - 0.75, z)

    UNDER = 0.6  # m inside the outline where the ground drops
    FINE = 0.2  # m grid spacing round the building
    # at a floor below grade the ground would show inside, not under it: there
    # it drops within the thickness of the wall, on a grid twice as fine
    UNDER_SUNKEN = 0.4

    def under(self, X, Y, d):
        """Points where the ground is lowered to pass under the floors."""
        low = d < -self.UNDER
        if self.site.get("sunken"):
            low |= (d < -self.UNDER_SUNKEN) & (_seg_distance(X, Y, self.site["sunken"]) < 0.1)
        return low

    def _finer(self, axis, centre: float, k: int):
        """The grid lines, halfway ones added across the sunken floors."""
        if not self.site.get("sunken"):
            return axis
        ring = np.concatenate([np.asarray(r, float) for r in self.site["sunken"]])[:, k] - centre
        half = (axis[:-1] + axis[1:]) / 2.0
        return np.sort(np.concatenate([axis, half[(half > ring.min() - 0.4) & (half < ring.max() + 0.4)]]))

    def grid(self):
        """Grid lines: FINE round the building so the drop under it stays
        under it, 1 m out to the extent, then widening to the hills."""
        E = self.t["extent_m"]
        F = self.R0 + 6.0
        fine = np.arange(-F, F + 1e-6, self.FINE)
        mid = np.arange(np.ceil(F), E + 1e-6, 1.0)
        far = np.geomspace(E + 8.0, 6 * E, 28)
        axis = np.concatenate([-far[::-1], -mid[::-1], fine, mid, far])
        return self.cx + self._finer(axis, self.cx, 0), self.cy + self._finer(axis, self.cy, 1)


class RealTerrain(Terrain):
    """The surveyed ground (realsite.Ground) with the house's pad graded
    into it: at finished grade round the building, easing into the survey
    over ``blend``. The pad stands at the survey's median height under the
    building, so cut and fill about balance. Heights stay relative to the
    drawings' datum: sea level is at ``sea_z``."""

    SEA_SHELF = 5.0  # m the sea floor drops below the water line
    CLEAR_EASE = 15.0  # m over which the clearing eases back into the photographs

    def __init__(self, site: dict, ground_meta: dict) -> None:
        from architectworks import realsite

        super().__init__(site)
        self.G = realsite.Ground(ground_meta, ground_meta["dir"], (self.cx, self.cy), site["true_north_deg"])
        ring = np.concatenate([np.asarray(r, float) for r in site["outline"]])
        xs = np.linspace(ring[:, 0].min(), ring[:, 0].max(), 12)
        ys = np.linspace(ring[:, 1].min(), ring[:, 1].max(), 12)
        X, Y = np.meshgrid(xs, ys)
        inside = _seg_distance(X, Y, site["outline"]) < 0
        self.pad_elev = float(np.median(self.G.elevation(X[inside], Y[inside])))
        self.sea_z = site["grade_m"] - self.pad_elev + 0.4
        self.clear_offset = None
        clear = site["terrain"].get("clear_m", 0.0)
        if clear > 0:

            def dist(X, Y):
                return _seg_distance(X, Y, site["outline"])

            box = (ring[:, 0].min(), ring[:, 1].min(), ring[:, 0].max(), ring[:, 1].max())
            self.clear_offset, _ = self.G.find_patch(dist, clear + self.CLEAR_EASE, box, reach=0.6 * self.t["extent_m"])
            self.G.clear_round(dist, clear, clear + self.CLEAR_EASE, self.clear_offset)
        mow = site["terrain"].get("mow_m", 0.0)
        if mow > 0:
            self.G.mow(lambda X, Y: _seg_distance(X, Y, site["outline"]), mow)
        bare = site["terrain"].get("bare") or []
        if len(bare) >= 3:
            ring = [list(map(float, q)) for q in bare] + [list(map(float, bare[0]))]
            self.G.lay_bare(lambda X, Y: _seg_distance(X, Y, [ring]))
        beds = site["terrain"].get("beds")
        if beds:
            self.G.lay_beds(lambda X, Y: _seg_distance(X, Y, site["outline"]), beds["out_m"])

    def bare(self, X, Y):
        """Points on the bare pad, where nothing is planted."""
        return self.G.bare_inside(X, Y)

    @property
    def has_beds(self) -> bool:
        return self.G.beds is not None

    def in_beds(self, X, Y):
        """Points in the gravel beds, where the garden grows."""
        return self.G.in_beds(X, Y)

    def survey(self, X, Y):
        """Survey heights, relative to the datum, with the sea floor pushed
        under the water line so the sea plane covers it."""
        e = self.G.elevation(X, Y)
        e = e - self.SEA_SHELF * (1.0 - _smoothstep(0.6, 2.0, e))
        return e - self.pad_elev + self.site["grade_m"]

    def height(self, X, Y, d=None):
        t, s = self.t, self.site
        if d is None:
            d = _seg_distance(X, Y, s["outline"])
        w = _smoothstep(t["pad_m"], t["pad_m"] + t["blend_m"], d)
        z = s["grade_m"] + w * (self.survey(X, Y) - s["grade_m"])
        return np.where(self.under(X, Y, d), s["grade_m"] - 0.75, z)

    def grid(self):
        """FINE round the building, 1 m out to 120 m, 4 m to the edge of the
        detailed survey, then widening to ten times that."""
        E = self.t["extent_m"]
        F = self.R0 + 6.0
        fine = np.arange(-F, F + 1e-6, self.FINE)
        mid = np.arange(np.ceil(F), 120.0 + 1e-6, 1.0)
        outer = np.arange(124.0, E + 1e-6, 4.0)
        far = np.geomspace(E + 12.0, 10 * E, 30)
        axis = np.concatenate([-far[::-1], -outer[::-1], -mid[::-1], fine, mid, outer, far])
        return self.cx + self._finer(axis, self.cx, 0), self.cy + self._finer(axis, self.cy, 1)

    def cover(self, X, Y):
        return self.G.cover(X, Y)


def ground_textures(T: RealTerrain, folder: str) -> dict:
    """The aerial photographs laid on the plan: a near one (0.5 m a pixel,
    over the detailed survey) and a far one (6 m, ten times as wide), as
    image files in ``folder``; made once per placement."""
    from architectworks import realsite

    from pathlib import Path

    E = T.t["extent_m"]
    near_box = (T.cx - E, T.cy - E, T.cx + E, T.cy + E)
    far_box = (T.cx - 10 * E, T.cy - 10 * E, T.cx + 10 * E, T.cy + 10 * E)
    near, far = os.path.join(folder, "ground_near.png"), os.path.join(folder, "ground_far.png")
    if not (os.path.exists(near) and os.path.exists(far)):
        # regraded to the season (realsite.season); the far photograph, which
        # has no infrared to read cover from, by the colour matrix that best
        # takes the near photograph to its regrade
        graded, taken = T.G.seasonal(near_box, 0.5)
        realsite.write_texture(Path(near), graded)
        M = realsite.colour_fit(taken[::4, ::4], graded[::4, ::4])
        realsite.write_texture(Path(far), realsite.apply_colour(M, T.G.raster("photo_far", far_box, 6.0)))
    out = {"near": {"file": near, "box": [float(v) for v in near_box]}, "far": {"file": far, "box": [float(v) for v in far_box]}}
    if T.has_beds:
        out["beds"] = beds_texture(T, folder)
    return out


BEDS_PX = 0.08  # m a pixel of the beds' mask


def beds_texture(T: RealTerrain, folder: str) -> dict:
    """Where the gravel beds are, as a grey image over a box round them
    (white in a bed, black outside, BEDS_PX a pixel); made once per layout."""
    from pathlib import Path

    from architectworks import realsite

    s = T.site
    reach = s["terrain"]["beds"]["out_m"] + 3.0  # past the edge's widest wander
    ring = np.concatenate([np.asarray(r, float) for r in s["outline"]])
    x0, y0 = ring[:, 0].min() - reach, ring[:, 1].min() - reach
    nx, ny = (int(math.ceil((ring[:, k].max() + reach - v) / BEDS_PX)) for k, v in ((0, x0), (1, y0)))
    box = (x0, y0, x0 + nx * BEDS_PX, y0 + ny * BEDS_PX)
    key = json.dumps([s["outline"], s["terrain"]["beds"]["out_m"], s["terrain"].get("bare") or [], BEDS_PX, 1])
    path = os.path.join(folder, f"ground_beds_{zlib.crc32(key.encode()):08x}.png")
    if not os.path.exists(path):
        m = T.G.beds_cover(*T.G.grid(box, BEDS_PX))
        realsite.write_texture(Path(path), np.repeat(m[..., None], 3, -1))
    return {"file": path, "box": [float(v) for v in box]}


def ground_from_photo(mat, tex: dict, detail_lum: float) -> None:
    """The ground material's colour becomes the aerial photograph's, with
    the close-up photo texture's light and dark laid over it: from a
    distance the ground has the site's own colours (dry grass, scrub,
    paths), up close the texture's grain."""
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    link = next((l for l in links if l.to_node == bsdf and l.to_socket.name == "Base Color"), None)
    detail = link.from_socket if link else None

    def photo(key, ext):
        uv = nodes.new("ShaderNodeUVMap")
        uv.uv_map = f"Site_{key}"
        im = nodes.new("ShaderNodeTexImage")
        im.image = bpy.data.images.load(tex[key]["file"], check_existing=True)
        im.extension = ext
        im.interpolation = "Cubic"
        links.new(uv.outputs["UV"], im.inputs["Vector"])
        return im

    near, far = photo("near", "CLIP"), photo("far", "EXTEND")
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    links.new(near.outputs["Alpha"], mix.inputs["Factor"])
    links.new(far.outputs["Color"], mix.inputs["A"])
    links.new(near.outputs["Color"], mix.inputs["B"])
    colour = mix.outputs["Result"]
    if detail is not None:
        bw = nodes.new("ShaderNodeRGBToBW")
        links.new(detail, bw.inputs["Color"])
        ratio = nodes.new("ShaderNodeMapRange")  # 1 at the texture's mean
        ratio.inputs["From Min"].default_value, ratio.inputs["From Max"].default_value = 0.0, detail_lum
        ratio.inputs["To Min"].default_value, ratio.inputs["To Max"].default_value = 0.25, 1.0
        ratio.clamp = False
        links.new(bw.outputs["Val"], ratio.inputs["Value"])
        mul = nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        links.new(colour, mul.inputs["A"])
        links.new(ratio.outputs["Result"], mul.inputs["B"])
        colour = mul.outputs["Result"]
    links.new(colour, bsdf.inputs["Base Color"])


def ground_beds(mat, tex: dict, gravel: dict, rgb, texture) -> None:
    """The gravel of the beds laid into the ground material: a second
    surface, textured as the gravel's own material is (``texture``:
    build.textured), mixed in by the beds' mask (beds_texture)."""
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) or nodes.get("Material Output")
    surf = next((l for l in links if l.to_node == out and l.to_socket.name == "Surface"), None)
    if out is None or surf is None:
        return
    stone = nodes.new("ShaderNodeBsdfPrincipled")
    stone.name = "Gravel BSDF"
    stone.inputs["Base Color"].default_value = (*rgb, 1.0)
    stone.inputs["Roughness"].default_value = 0.85
    if "Specular IOR Level" in stone.inputs:
        stone.inputs["Specular IOR Level"].default_value = 0.35
    texture(mat, gravel, rgb, bsdf=stone)
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "Site_beds"
    im = nodes.new("ShaderNodeTexImage")
    im.image = bpy.data.images.load(tex["file"], check_existing=True)
    im.image.colorspace_settings.name = "Non-Color"
    im.extension = "EXTEND"
    im.interpolation = "Linear"
    links.new(uv.outputs["UV"], im.inputs["Vector"])
    sep = nodes.new("ShaderNodeSeparateColor")
    links.new(im.outputs["Color"], sep.inputs["Color"])
    mix = nodes.new("ShaderNodeMixShader")
    src = surf.from_socket
    links.remove(surf)
    links.new(sep.outputs["Red"], mix.inputs["Fac"])
    links.new(src, mix.inputs[1])
    links.new(stone.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])


HAZE = 1.5e-4  # extinction per metre: about 26 km visibility, a clear day on the coast


def haze_per_m(site: dict) -> float:
    """Extinction per metre for the sky's visibility (Koschmieder: a dark
    object fades to 2% contrast at 3.912 / extinction)."""
    km = ((site.get("sky") or {}).get("visibility_km")) or 3.912 / HAZE / 1000.0
    return 3.912 / (km * 1000.0)


def horizon_radiance(hdr: str) -> tuple[float, float, float]:
    """The sky photograph's light along the horizon (its lowest 3 degrees,
    all round, less the sun's glare): the colour distant ground fades to."""
    import cv2

    img = cv2.imread(hdr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return (0.35, 0.38, 0.42)
    h = img.shape[0]
    band = img[int(h * (0.5 - 3 / 180)) : int(h * 0.5), :, ::-1].reshape(-1, 3).astype(np.float64)
    lum = band @ np.array([0.2126, 0.7152, 0.0722])
    return tuple(float(v) for v in band[lum < np.percentile(lum, 95)].mean(0))


def add_haze(mat, colour, beta: float = HAZE) -> None:
    """Aerial perspective on a surface: of its own light, exp(-beta d)
    reaches the camera d metres away, and the rest is made up by the air's,
    lit like the horizon. Distant ridges go pale and blue-grey as they do
    from any hill on the coast."""
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) or nodes.get("Material Output")
    surf = next((l for l in links if l.to_node == out and l.to_socket.name == "Surface"), None)
    if out is None or surf is None:
        return
    cam = nodes.new("ShaderNodeCameraData")
    k = nodes.new("ShaderNodeMath")
    k.operation = "MULTIPLY"
    k.inputs[1].default_value = -beta
    links.new(cam.outputs["View Distance"], k.inputs[0])
    e = nodes.new("ShaderNodeMath")
    e.operation = "EXPONENT"
    links.new(k.outputs["Value"], e.inputs[0])
    f = nodes.new("ShaderNodeMath")
    f.operation = "SUBTRACT"
    f.inputs[0].default_value = 1.0
    links.new(e.outputs["Value"], f.inputs[1])
    air = nodes.new("ShaderNodeEmission")
    air.inputs["Color"].default_value = (*colour, 1.0)
    air.inputs["Strength"].default_value = 1.0
    mix = nodes.new("ShaderNodeMixShader")
    src = surf.from_socket
    links.remove(surf)
    links.new(f.outputs["Value"], mix.inputs["Fac"])
    links.new(src, mix.inputs[1])
    links.new(air.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])


def matte(mat, rough: float = 0.9, specular: float = 0.25) -> None:
    """Hillside, not floor: vegetation seen from afar has no sheen, so the
    ground reflects little of the sky and is never smoother than ``rough``."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        return
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    r = next((l for l in links if l.to_node == bsdf and l.to_socket.name == "Roughness"), None)
    if r is None:
        bsdf.inputs["Roughness"].default_value = max(rough, bsdf.inputs["Roughness"].default_value)
        return
    mx = nodes.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    mx.inputs[1].default_value = rough
    src = r.from_socket
    links.remove(r)
    links.new(src, mx.inputs[0])
    links.new(mx.outputs["Value"], bsdf.inputs["Roughness"])


def mean_luminance(path: str) -> float:
    import cv2

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return 0.2
    small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255.0
    lin = np.where(small <= 0.04045, small / 12.92, ((small + 0.055) / 1.055) ** 2.4)
    return float((lin @ np.array([0.2126, 0.7152, 0.0722])).mean())


def build_sea(T: RealTerrain, coll) -> None:
    """The Pacific: a plane at sea level out to the horizon, dark water
    with a fine chop that catches the sky."""
    R = 40_000.0
    me = bpy.data.meshes.new("SiteSea")
    z = T.sea_z
    me.from_pydata([(T.cx - R, T.cy - R, z), (T.cx + R, T.cy - R, z), (T.cx + R, T.cy + R, z), (T.cx - R, T.cy + R, z)], [], [(0, 1, 2, 3)])
    mat = bpy.data.materials.new("M_Sea")
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.005, 0.024, 0.038, 1.0)
    # from a cliff the chop is far smaller than a pixel, and what reaches the
    # eye is the sky smeared by all those slopes, not a mirror of it
    bsdf.inputs["Roughness"].default_value = 0.16
    bsdf.inputs["IOR"].default_value = 1.333
    tc = nodes.new("ShaderNodeTexCoord")
    bump_in = None
    for scale, strength in ((0.35, 0.35), (2.2, 0.2)):
        n = nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = 6.0
        links.new(tc.outputs["Object"], n.inputs["Vector"])
        b = nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = strength
        b.inputs["Distance"].default_value = 0.05
        links.new(n.outputs["Fac"], b.inputs["Height"])
        if bump_in is not None:
            links.new(bump_in, b.inputs["Normal"])
        bump_in = b.outputs["Normal"]
    links.new(bump_in, bsdf.inputs["Normal"])
    me.materials.append(mat)
    ob = bpy.data.objects.new("SiteSea", me)
    coll.objects.link(ob)


def build_terrain(site: dict, coll, material, ground: dict | None = None) -> Terrain:
    T = RealTerrain(site, ground) if ground else Terrain(site)
    xs, ys = T.grid()
    X, Y = np.meshgrid(xs, ys)
    Z = T.height(X, Y)
    ny, nx = X.shape
    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    i = np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]
    faces = np.stack([i, i + 1, i + nx + 1, i + nx], -1).reshape(-1, 4)
    me = bpy.data.meshes.new("SiteTerrain")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    uv = me.uv_layers.new(name="UVMap")
    vidx = np.zeros(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", vidx)
    uvs = verts[vidx][:, :2]  # metres: the shader scales to the texture's tile
    uv.data.foreach_set("uv", uvs.ravel())
    if isinstance(T, RealTerrain):
        bare = site["terrain"].get("bare") or []
        tag = f"_bare{zlib.crc32(json.dumps(bare).encode()):08x}" if bare else ""
        folder = os.path.join(T.G.dir, f"plan_{site['true_north_deg']:.2f}_{T.cx:.2f}_{T.cy:.2f}_clear{site['terrain'].get('clear_m', 0.0):.1f}_mow{site['terrain'].get('mow_m', 0.0):.1f}{tag}_season3")
        os.makedirs(folder, exist_ok=True)
        T.textures = ground_textures(T, folder)
        for key, g in T.textures.items():
            x0, y0, x1, y1 = g["box"]
            lay = me.uv_layers.new(name=f"Site_{key}")
            lay.data.foreach_set("uv", np.column_stack([(uvs[:, 0] - x0) / (x1 - x0), (uvs[:, 1] - y0) / (y1 - y0)]).ravel())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    if material is not None:
        me.materials.append(material)
    ob = bpy.data.objects.new("SiteTerrain", me)
    coll.objects.link(ob)
    T.xs, T.ys, T.Z = xs, ys, Z
    if isinstance(T, RealTerrain):
        build_sea(T, coll)
    global LAST_TERRAIN
    LAST_TERRAIN = T
    return T


def sample_height(T: Terrain, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear height on the terrain grid."""
    i = np.clip(np.searchsorted(T.xs, x) - 1, 0, len(T.xs) - 2)
    j = np.clip(np.searchsorted(T.ys, y) - 1, 0, len(T.ys) - 2)
    fx = (x - T.xs[i]) / (T.xs[i + 1] - T.xs[i])
    fy = (y - T.ys[j]) / (T.ys[j + 1] - T.ys[j])
    z00, z10, z01, z11 = T.Z[j, i], T.Z[j, i + 1], T.Z[j + 1, i], T.Z[j + 1, i + 1]
    return (z00 * (1 - fx) + z10 * fx) * (1 - fy) + (z01 * (1 - fx) + z11 * fx) * fy


def in_view(px, py, views, margin: float = 0.0) -> np.ndarray:
    """Points between a camera and the building it looks at: inside the
    wedge from the camera (1.5 m wide there) to the building's span (plus
    3 m) at the target, widened by ``margin`` (a plant's reach: a tree
    standing outside the wedge can still hang its crown in front of the
    lens). ``views`` is [((cx, cy), (tx, ty), half_span)]."""
    hit = np.zeros(np.shape(px), bool)
    for (cx, cy), (tx, ty), half in views or []:
        ux, uy = tx - cx, ty - cy
        L = math.hypot(ux, uy) or 1e-9
        ux, uy = ux / L, uy / L
        along = (px - cx) * ux + (py - cy) * uy
        side = np.abs(-(px - cx) * uy + (py - cy) * ux)
        hit |= (along > -2.0 - margin) & (along < L) & (side < 1.5 + margin + (half + 3.0) * np.clip(along, 0, None) / L)
    return hit


def in_sector(T: Terrain, px, py, b0: float, b1: float) -> np.ndarray:
    """Points whose compass bearing from the middle of the building lies
    clockwise from ``b0`` to ``b1`` (degrees)."""
    a = np.degrees(np.arctan2(np.asarray(py) - T.cy, np.asarray(px) - T.cx))
    bearing = (T.site["true_north_deg"] - a) % 360.0
    return (bearing - b0) % 360.0 <= (b1 - b0) % 360.0


class Garden:
    """What the garden plantings share as each is laid: the drifts already
    placed (middle and half-width), so a new drift goes where the others
    are not, and every plant already placed with its reach, so no two
    plants of any kind grow into each other."""

    CELL = 1.0  # m; twice the largest REACH

    def __init__(self) -> None:
        self.mids = np.zeros((0, 3))
        self.cells: dict = {}

    @staticmethod
    def reach(spacing: float) -> float:
        """How far a plant spreads, as far as its neighbours of other kinds
        go: half its own spacing, up to half a metre (a yucca's spacing is
        about yuccas being few, not big)."""
        return min(0.5 * spacing, 0.5)

    def clear(self, q, r: float) -> bool:
        ci, cj = int(q[0] // self.CELL), int(q[1] // self.CELL)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for ox, oy, orr in self.cells.get((ci + di, cj + dj), ()):
                    if math.hypot(ox - q[0], oy - q[1]) < r + orr:
                        return False
        return True

    def add(self, q, r: float) -> None:
        self.cells.setdefault((int(q[0] // self.CELL), int(q[1] // self.CELL)), []).append((float(q[0]), float(q[1]), r))


def _in_band(T: Terrain, plant: dict, p: np.ndarray):
    """Which of the points ``p`` the planting's band allows (near to far
    from the outline, its bearing, bare pad and beds, its cover), and their
    distance from the outline."""
    d = _seg_distance(p[:, 0], p[:, 1], T.site["outline"])
    ok = (d >= plant["near_m"]) & (d <= plant["far_m"])
    if plant.get("bearing"):
        ok &= in_sector(T, p[:, 0], p[:, 1], *plant["bearing"])
    if hasattr(T, "bare") and not plant.get("garden"):
        ok &= ~T.bare(p[:, 0], p[:, 1])
    if plant.get("garden") and getattr(T, "has_beds", False):
        ok &= T.in_beds(p[:, 0], p[:, 1])
    if isinstance(T, RealTerrain) and ok.any():
        from architectworks.realsite import COVER

        c = T.cover(p[ok, 0], p[ok, 1])
        on = plant.get("cover", "any")
        ok[ok] = (c != COVER.index("water")) if on == "any" else (c == COVER.index(on))
    return ok, d


def _drifts(T: Terrain, plant: dict, k: int, rng, garden: Garden | None) -> np.ndarray:
    """``k`` drifts for a planting: (x, y, half-width, aspect, angle) each.
    Each middle is the best of a dozen places in the band, the one farthest
    from the drifts already laid (a garden's of every kind), so the drifts
    spread over the beds with open gravel between them."""
    R = plant["far_m"] + T.R0
    half = 0.5 * plant["drift_m"]
    cand = np.zeros((0, 2))
    for _ in range(8):
        c = np.stack([T.cx + rng.uniform(-R, R, k * 60), T.cy + rng.uniform(-R, R, k * 60)], 1)
        cand = np.vstack([cand, c[_in_band(T, plant, c)[0]]])
        if len(cand) >= k * 12:
            break
    if len(cand) == 0:
        return np.zeros((0, 5))
    placed = garden.mids if garden is not None else np.zeros((0, 3))
    out = []
    for _ in range(k):
        pick = cand[rng.integers(0, len(cand), 12)]
        if len(placed):
            gap = np.hypot(pick[:, None, 0] - placed[None, :, 0], pick[:, None, 1] - placed[None, :, 1]) - placed[None, :, 2] - half
            q = pick[int(np.argmax(gap.min(1)))]
        else:
            q = pick[0]
        placed = np.vstack([placed, [q[0], q[1], half]])
        out.append([q[0], q[1], half, rng.uniform(1.0, 1.8), rng.uniform(0, math.pi)])
    if garden is not None:
        garden.mids = placed
    return np.asarray(out)


def scatter(T: Terrain, plant: dict, seed: int, views=None) -> np.ndarray:
    """Points (x, y) between ``near`` and ``far`` from the outline, at least
    ``spacing`` apart; returns as many as fit, up to ``count``. Spaced
    plants (trees, shrubs, rocks) keep out of the ``views`` (see in_view)
    unless they are ``low``; ground cover, which has no spacing, does not,
    but thins out toward the far edge of its band. Nothing grows on the
    bare pad but a ``garden``, and with gravel beds (terrain.beds) a garden
    grows only in them, each plant clear of the others of every kind. With
    ``drift_m`` the plants gather in drifts about that wide, filled as a
    garden fills them, a gap between one drift and the next."""
    rng = np.random.default_rng(seed)
    R = plant["far_m"] + T.R0
    want, sp = plant["count"], plant["spacing_m"]
    drift = plant.get("drift_m", 0.0)
    garden = None
    if plant.get("garden"):
        garden = getattr(T, "garden", None)
        if garden is None:
            garden = T.garden = Garden()
    reach = Garden.reach(sp)
    if drift > 0:
        # a drift holds about two thirds of the plants that would fit in it
        # shoulder to shoulder: full enough to read as a planted drift, with
        # the gravel showing between one drift and the next
        per = float(np.clip(0.6 * (drift / sp) ** 2, 4, 60)) if sp > 0 else 12.0
        mids = _drifts(T, plant, max(1, round(want / per)), rng, garden)
        if len(mids) == 0:
            return np.zeros((0, 2))
    out = np.zeros((0, 2))
    for _ in range(40):
        n = max(64, (want - len(out)) * 6)
        if drift > 0:
            # evenly through an ellipse round each middle, at its own turn
            m = mids[rng.integers(0, len(mids), n)]
            r, a = np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2 * math.pi, n)
            u, v = m[:, 2] * np.sqrt(m[:, 3]) * r * np.cos(a), m[:, 2] / np.sqrt(m[:, 3]) * r * np.sin(a)
            p = np.stack([m[:, 0] + u * np.cos(m[:, 4]) - v * np.sin(m[:, 4]), m[:, 1] + u * np.sin(m[:, 4]) + v * np.cos(m[:, 4])], 1)
        else:
            p = np.stack([T.cx + rng.uniform(-R, R, n), T.cy + rng.uniform(-R, R, n)], 1)
        ok, d = _in_band(T, plant, p)
        p, d = p[ok], d[ok]
        if sp <= 0:
            # ground cover thins out over the outer part of its band rather
            # than stopping along a line
            near, far = plant["near_m"], plant["far_m"]
            p = p[rng.uniform(0, 1, len(p)) < 1.0 - _smoothstep(near + 0.5 * (far - near), far, d)]
        if sp > 0 and views and plant.get("low"):
            pass  # too low to stand in anyone's way
        elif sp > 0 and views and plant.get("clear_views", True):
            p = p[~in_view(p[:, 0], p[:, 1], views, margin=0.6 * sp)]
        elif sp > 0 and views:
            # a stand the photographs show stands where it stands; only the
            # first 15 m in front of each camera stay clear, so its trees
            # frame the view rather than fill the lens
            short = []
            for (cx, cy), (tx, ty), _ in views:
                L = math.hypot(tx - cx, ty - cy) or 1e-9
                k = min(1.0, 15.0 / L)
                short.append(((cx, cy), (cx + (tx - cx) * k, cy + (ty - cy) * k), 0.0))
            p = p[~in_view(p[:, 0], p[:, 1], short, margin=0.6 * sp)]
        if sp > 0:
            # at least ``sp`` apart: a grid of cells ``sp`` wide, and each
            # new point checked against the points in the nine round it
            cells: dict = {}
            for q in out:
                cells.setdefault((int(q[0] // sp), int(q[1] // sp)), []).append(q)
            keep = []
            for q in p:
                if len(out) + len(keep) >= want:
                    break
                ci, cj = int(q[0] // sp), int(q[1] // sp)
                near = [o for di in (-1, 0, 1) for dj in (-1, 0, 1) for o in cells.get((ci + di, cj + dj), ())]
                if near and min(math.hypot(o[0] - q[0], o[1] - q[1]) for o in near) < sp:
                    continue
                if garden is not None:
                    if not garden.clear(q, reach):
                        continue
                    garden.add(q, reach)
                keep.append(q)
                cells.setdefault((ci, cj), []).append(q)
            out = np.vstack([out, np.asarray(keep).reshape(-1, 2)])
            left = want - len(out)
            if drift > 0 and left > 0 and len(keep) < 0.2 * (left + len(keep)):
                # the drifts are full: start new ones, where the gravel is open
                more = _drifts(T, plant, max(1, round(left / per)), rng, garden)
                mids = np.vstack([mids, more]) if len(more) else mids
        else:
            out = np.vstack([out, p[: want - len(out)]])
        if len(out) >= want:
            break
    return out[:want]


def _instancer_tree(name: str, source) -> bpy.types.NodeTree:
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n, link = ng.nodes, ng.links.new
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    inst = n.new("GeometryNodeInstanceOnPoints")
    coll = n.new("GeometryNodeCollectionInfo")
    coll.inputs["Collection"].default_value = source
    coll.inputs["Separate Children"].default_value = True
    coll.inputs["Reset Children"].default_value = True
    coll.transform_space = "ORIGINAL"
    rot, scl, var = (n.new("GeometryNodeInputNamedAttribute") for _ in range(3))
    rot.data_type = scl.data_type = "FLOAT"
    var.data_type = "INT"
    rot.inputs["Name"].default_value, scl.inputs["Name"].default_value, var.inputs["Name"].default_value = "aw_rot", "aw_scale", "aw_variant"
    euler = n.new("ShaderNodeCombineXYZ")
    link(rot.outputs["Attribute"], euler.inputs["Z"])
    # points flagged ``aw_hide`` are left out (see hide_in_view); with no such
    # attribute nothing is
    hide = n.new("GeometryNodeInputNamedAttribute")
    hide.data_type = "BOOLEAN"
    hide.inputs["Name"].default_value = "aw_hide"
    drop = n.new("GeometryNodeDeleteGeometry")
    drop.domain = "POINT"
    link(gi.outputs["Geometry"], drop.inputs["Geometry"])
    link(hide.outputs["Attribute"], drop.inputs["Selection"])
    link(drop.outputs["Geometry"], inst.inputs["Points"])
    link(coll.outputs["Instances"], inst.inputs["Instance"])
    inst.inputs["Pick Instance"].default_value = True
    link(var.outputs["Attribute"], inst.inputs["Instance Index"])
    link(euler.outputs["Vector"], inst.inputs["Rotation"])
    link(scl.outputs["Attribute"], inst.inputs["Scale"])
    link(inst.outputs["Instances"], go.inputs["Geometry"])
    return ng


def set_controls(source, controls: dict) -> list[str]:
    """Set the model's own material controls: unlinked inputs of the node
    groups in its materials, by name. Returns the inputs set."""
    done, hit = set(), []
    for ob in source.all_objects:
        for slot in getattr(ob, "material_slots", []):
            mat = slot.material
            if mat is None or mat.name in done or mat.node_tree is None:
                continue
            done.add(mat.name)
            for node in mat.node_tree.nodes:
                if node.type != "GROUP":
                    continue
                for name, value in controls.items():
                    sock = node.inputs.get(name)
                    if sock is not None and not sock.is_linked:
                        sock.default_value = value
                        hit.append(f"{mat.name}.{name}")
    return hit


def plant_source(sources_parent, model_blend: str, spec: dict, log):
    """The model's collection, loaded once: a second planting of the same
    model with the same material controls shares the first one's meshes
    (a fir is 200 MB of leaves; two copies of it are what tips a render
    out of memory)."""
    mid = spec["model"]
    controls = spec.get("controls") or {}
    key = json.dumps([mid, model_blend, controls], sort_keys=True)
    for c in sources_parent.children:
        if c.get("aw_key") == key:
            return c
    with bpy.data.libraries.load(model_blend, link=False) as (src, dst):
        want = next((c for c in (f"{mid}_LOD0", f"{mid}_static", mid) if c in src.collections), None)
        if want is None:
            log(f"site: {mid} has none of the expected collections; skipped")
            return None
        dst.collections = [want]
    source = dst.collections[0]
    source.name = f"SITE_SRC_{mid}"
    source["aw_key"] = key
    if controls:
        hit = set_controls(source, controls)
        if not hit:
            log(f"site: {mid} has no material inputs named {sorted(controls)}")
    sources_parent.children.link(source)
    return source


# plants no taller than this (as planted, at their largest) never stand in a
# camera's line of sight to the building: succulents, mats, low rocks
LOW_M = 0.6


def model_height(source) -> float:
    """The tallest variant's height above its origin (m)."""
    return max((max(c[2] for c in ob.bound_box) * ob.scale[2] for ob in source.objects if ob.type == "MESH"), default=0.0)


def plant(T: Terrain, coll, sources_parent, model_blend: str, spec: dict, seed: int, log, views=None) -> int:
    mid = spec["model"]
    source = plant_source(sources_parent, model_blend, spec, log)
    if source is None:
        return 0
    variants = len(source.objects)
    low = model_height(source) * spec["scale"][1] <= LOW_M
    pts = scatter(T, dict(spec, low=low), seed, views)
    if len(pts) == 0:
        return 0
    rng = np.random.default_rng(seed + 1)
    z = sample_height(T, pts[:, 0], pts[:, 1])
    me = bpy.data.meshes.new(f"Plant_{mid}")
    me.from_pydata(np.column_stack([pts, z]).tolist(), [], [])
    lo, hi = spec["scale"]
    for nm, typ, vals in (
        ("aw_rot", "FLOAT", rng.uniform(0, 2 * math.pi, len(pts))),
        ("aw_scale", "FLOAT", rng.uniform(lo, hi, len(pts))),
        ("aw_variant", "INT", rng.integers(0, max(1, variants), len(pts))),
    ):
        a = me.attributes.new(nm, typ, "POINT")
        a.data.foreach_set("value", vals.tolist())
    ob = bpy.data.objects.new(f"Plant_{mid}", me)
    ob["aw_model"] = mid
    # what hide_in_view goes by: low plants are left alone, like ground cover
    ob["aw_spacing"] = 0.0 if low else float(spec["spacing_m"])
    coll.objects.link(ob)
    mod = ob.modifiers.new("Instances", "NODES")
    mod.node_group = _instancer_tree(f"AW_Instance_{mid}", source)
    return len(pts)


def plant_at(coll, sources_parent, model_blend: str, entry: dict, seed: int, log) -> int:
    """Plants whose places the resolver worked out (on the living roofs, and
    in pots indoors): ``entry["points"]`` is [x, y, z, rotation, scale] each;
    ``entry["variant"]``, if given, says which of the model's plants."""
    mid = entry["model"]
    source = plant_source(sources_parent, model_blend, {"model": mid}, log)
    if source is None or not entry["points"]:
        return 0
    pts = np.asarray(entry["points"], float)
    rng = np.random.default_rng(seed)
    me = bpy.data.meshes.new(f"Plant_{mid}_{entry['roof']}")
    me.from_pydata(pts[:, :3].tolist(), [], [])
    for nm, typ, vals in (
        ("aw_rot", "FLOAT", pts[:, 3]),
        ("aw_scale", "FLOAT", pts[:, 4]),
        ("aw_variant", "INT", np.full(len(pts), entry["variant"] % max(1, len(source.objects))) if entry.get("variant") is not None else rng.integers(0, max(1, len(source.objects)), len(pts))),
    ):
        a = me.attributes.new(nm, typ, "POINT")
        a.data.foreach_set("value", vals.tolist())
    ob = bpy.data.objects.new(f"Plant_{mid}_{entry['roof']}", me)
    ob["aw_model"] = mid
    ob["aw_spacing"] = 0.0  # low: never hidden from a camera
    coll.objects.link(ob)
    mod = ob.modifiers.new("Instances", "NODES")
    mod.node_group = _instancer_tree(f"AW_Instance_{mid}_{entry['roof']}", source)
    return len(pts)


def hide_in_view(views=None) -> int:
    """For one more camera, after planting: hide the spaced plants (trees,
    shrubs, rocks) standing in its line of sight to the building, as
    ``scatter`` keeps them out of the site cameras' (``views`` as for
    in_view). The plants stay in the file; this only flags them for the
    renders that follow. ``hide_in_view()`` shows them all again. Returns
    how many are hidden."""
    hidden = 0
    for ob in bpy.data.objects:
        if "aw_model" not in ob or ob.type != "MESH":
            continue
        me = ob.data
        if "aw_hide" in me.attributes:
            me.attributes.remove(me.attributes["aw_hide"])
        sp = float(ob.get("aw_spacing", 0.0))
        if not views or sp <= 0 or len(me.vertices) == 0:
            me.update()
            continue
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ np.asarray(ob.matrix_world)[:3, :3].T + np.asarray(ob.matrix_world)[:3, 3]
        mask = in_view(co[:, 0], co[:, 1], views, margin=0.6 * sp)
        if mask.any():
            a = me.attributes.new("aw_hide", "BOOLEAN", "POINT")
            a.data.foreach_set("value", mask.tolist())
            hidden += int(mask.sum())
        me.update()
    return hidden


def make_paths_absolute() -> None:
    for img in bpy.data.images:
        if img.filepath and not img.packed_file:
            img.filepath = bpy.path.abspath(img.filepath, library=img.library)


def set_sky(site: dict, sky: dict | None = None, strength: float = 0.12):
    """The photographed sky when one is fetched, turned so its sun stands on
    the computed bearing and lighting the scene by itself (its sun is
    unclipped); else Blender's physical sky with a sun lamp."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("SiteSky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    sun = site["sun"]
    d = Vector(sun["direction"])
    if sky and sky.get("sun"):
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(sky["hdr"], check_existing=True)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        # the Mapping node turns the lookup direction: a world direction at
        # angle t shows the photo at angle t + rot, so the photo's sun (at
        # angle h) lands on the computed bearing when rot = h - t
        h = math.radians(sky["sun"]["angle_deg"])
        t = math.atan2(d.y, d.x)
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, h - t)
        nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.0
        # a fine importance map, so the small, very bright sun is sampled
        # cleanly instead of as fireflies
        if hasattr(world.cycles, "sampling_method"):
            world.cycles.sampling_method = "MANUAL"
        if hasattr(world.cycles, "sample_map_resolution"):
            world.cycles.sample_map_resolution = 2048
        el_sky = sky["sun"]["elevation_deg"]
        return {"kind": "hdri", "asset": sky.get("asset"), "rotation_deg": round(math.degrees(h - t), 2), "sun_elevation_photo_deg": round(el_sky, 1), "sun_elevation_computed_deg": sun["elevation_deg"]}
    sky_node = nt.nodes.new("ShaderNodeTexSky")
    for kind in ("MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "HOSEK_WILKIE"):
        try:
            sky_node.sky_type = kind
            break
        except TypeError:
            continue
    if hasattr(sky_node, "sun_disc"):
        sky_node.sun_disc = False
    if hasattr(sky_node, "sun_elevation"):
        sky_node.sun_elevation = math.radians(sun["elevation_deg"])
        # Blender measures the sky's sun rotation from +Y toward -X
        sky_node.sun_rotation = math.atan2(-d.x, d.y) % (2 * math.pi)
    nt.links.new(sky_node.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength
    lamp = bpy.data.objects.new("SiteSun", bpy.data.lights.new("SiteSun", "SUN"))
    lamp.data.energy = 3.4
    lamp.data.angle = math.radians(0.6)
    lamp.data.color = (1.0, 0.95, 0.86)
    lamp.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lamp)
    return {"kind": "physical sky"}


def build_site(site: dict, assets: dict | None, materials: dict, log, views=None, texture=None) -> dict:
    scene = bpy.context.scene
    coll = bpy.data.collections.new(SITE)
    scene.collection.children.link(coll)
    sources = bpy.data.collections.new("SITE_SOURCES")
    scene.collection.children.link(sources)
    ground = materials.get(site["terrain"]["ground"])
    real = (assets or {}).get("ground") if site["terrain"].get("source") == "usgs" else None
    if site["terrain"].get("source") == "usgs" and not real:
        log("site: the real ground is not fetched (aw assets); inventing it")
    T = build_terrain(site, coll, ground, real)
    if real and ground is not None:
        detail = ((assets or {}).get("materials", {}).get(site["terrain"]["ground"]) or {}).get("maps", {}).get("diff")
        ground_from_photo(ground, T.textures, mean_luminance(detail) if detail else 0.2)
        beds = site["terrain"].get("beds")
        gravel = ((assets or {}).get("materials", {}) or {}).get(beds["ground"]) if beds else None
        if beds and "beds" in T.textures and gravel and texture is not None:
            g = materials.get(beds["ground"])
            ground_beds(ground, T.textures["beds"], gravel, tuple(g.diffuse_color[:3]) if g else (0.4, 0.35, 0.28), texture)
        elif beds:
            log("site: the beds' gravel is not fetched (aw assets); the beds are bare ground")
    counts = {}
    models = (assets or {}).get("models", {})
    for k, p in enumerate(site["planting"]):
        blend = models.get(p["model"])
        if not blend:
            counts[p["model"]] = "not fetched"
            continue
        n = plant(T, coll, sources, blend, p, site["terrain"]["seed"] * 1000 + k, log, views)
        was = counts.get(p["model"])
        counts[p["model"]] = was + n if isinstance(was, int) else n
    for k, e in enumerate(site.get("roof_planting", [])):
        blend = models.get(e["model"])
        key = f"{e['model']} ({'indoors' if e['roof'].startswith('interior_') else 'roofs'})"
        if not blend:
            counts[key] = "not fetched"
            continue
        n = plant_at(coll, sources, blend, e, site["terrain"]["seed"] * 1000 + 500 + k, log)
        was = counts.get(key)
        counts[key] = was + n if isinstance(was, int) else n
    make_paths_absolute()
    for lc in bpy.context.view_layer.layer_collection.children:
        if lc.name == "SITE_SOURCES":
            lc.exclude = True
    sky = set_sky(site, (assets or {}).get("sky"))
    if ground is not None:
        matte(ground)
    if sky["kind"] == "hdri":
        haze = horizon_radiance((assets or {})["sky"]["hdr"])
        beta = haze_per_m(site)
        for m in (ground, bpy.data.materials.get("M_Sea")):
            if m is not None:
                add_haze(m, haze, beta)
        sky["haze"] = {"per_m": beta, "colour": [round(v, 3) for v in haze]}
    scene = bpy.context.scene
    for vt in ("AgX", "Filmic", "Standard"):
        try:
            scene.view_settings.view_transform = vt
            break
        except TypeError:
            continue
    scene.view_settings.exposure = (site.get("sky") or {}).get("exposure", 0.0) if sky["kind"] == "hdri" else 0.3
    log(f"site: terrain {len(T.xs)}x{len(T.ys)} grid; planting {counts}")
    out = {"terrain_grid": [len(T.xs), len(T.ys)], "planting": counts, "sun": site["sun"], "sky": sky}
    if isinstance(T, RealTerrain):
        out["ground"] = {"source": T.G.meta.get("source"), "lat": T.G.lat, "lon": T.G.lon, "pad_elevation_m": round(T.pad_elev, 2), "sea_z": round(T.sea_z, 3), "textures": T.textures, "clearing_from": T.clear_offset}
        log(f"site: real ground, pad at {T.pad_elev:.1f} m above sea level, sea at z = {T.sea_z:.1f} m")
        if T.clear_offset:
            log(f"site: round the house, ground borrowed from {T.clear_offset[0]:+.0f}, {T.clear_offset[1]:+.0f} m (plan) away")
    return out
