"""Big Sur's own plants, modelled here.

Poly Haven's plants were photographed in South Africa and Europe; none of
them grows on the Big Sur coast. These are built from the plants' field
marks instead: leaf counts, sizes, shapes and colours as the field guides
give them, and what each looks like at the end of August, when the site's
sun is set. All are solid (no leaf cards): thick succulent leaves, spines,
stalks and seed heads.

    dudleya_farinosa       bluff lettuce: clumps of small chalky rosettes,
                           red-tipped in the sun, some with pale yellow
                           flowers on red stalks, some stalks gone dry
    dudleya_caespitosa     sea lettuce: bigger, greener rosettes, many to a
                           clump
    hesperoyucca_whipplei  chaparral yucca: a ball of stiff blue-grey
                           spines; the ones that bloomed in spring hold up
                           a dry stalk of seed capsules and are dying back
    sedum_spathulifolium   Pacific stonecrop: mats of tiny blue-grey and
                           purple rosettes
    eriogonum_latifolium   coast buckwheat: grey-green mounds with round
                           flower heads gone pink and rust

Runs inside Blender (bpy):

    python blendgen/nativeplants.py ID OUT.blend

and writes OUT.blend the way Poly Haven ships a model: collections named
ID_LOD0, ID_LOD1 whose objects are the variants, each standing at the origin (metres, +Z
up), with one material whose pictures are images named ID_diff, ID_rough
and ID_nor, packed into the file. The planting (landscape.plant_source) and
the web copies (webplants.py) read it as they read Poly Haven's. The
file holds two levels of detail, ID_LOD0 for the renders and ID_LOD1 for
the web copies; each collection says what kind of plant it is for the web
copies (``aw_kind``) and how many triangles a variant may keep there
(``aw_budget``).
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import bpy
import numpy as np

GOLDEN = math.pi * (3.0 - math.sqrt(5.0))  # the angle between successive leaves
# the coarse level of detail (ID_LOD1, for the web copies): the same plants,
# leaf for leaf, with each leaf, stalk and seed head cut from fewer faces
COARSE = False
FARINA = np.array([0.93, 0.94, 0.91])  # the white wax bloom on dudleya and stonecrop


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---- pictures ----------------------------------------------------------------
#
# Each model has one picture: an atlas of columns, one per kind of surface
# (a young leaf, an old one, a dead one, a stalk, a flower...). Within a
# column the picture runs along the part from bottom to top (v) and round it
# from left to right (u): the left half is a leaf's upper face, the right
# half its underside.


def noise(shape, scale_px: float, rng) -> np.ndarray:
    """Smooth random field, mean 0, sd about 1 (wraps round)."""
    h, w = shape
    f = np.fft.fft2(rng.standard_normal(shape))
    ky, kx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    f *= np.exp(-2 * (math.pi * scale_px) ** 2 * (kx**2 + ky**2))
    n = np.real(np.fft.ifft2(f))
    return n / (n.std() + 1e-9)


def atlas(columns: list[dict], rng, cw: int = 64, h: int = 256):
    """Colour (sRGB), roughness and height pictures for ``columns``. Each
    column dict: base (upper face), under, tip (colour toward the tip, from
    ``tip_from`` along), farina (share of white bloom, strongest at the
    base and underneath), mottle, streak (fine lines along the part, as on a
    yucca leaf), spots (patches where the bloom is rubbed off), rough."""
    w = cw * len(columns)
    diff = np.zeros((h, w, 3))
    rough = np.zeros((h, w))
    height = np.zeros((h, w))
    v = (np.arange(h) + 0.5) / h
    a = (np.arange(cw) + 0.5) / cw
    V, A = np.meshgrid(v, a, indexing="ij")
    top = (A < 0.5)[..., None]
    for k, c in enumerate(columns):
        base = np.asarray(c["base"], float)
        under = np.asarray(c.get("under", base), float)
        tip = np.asarray(c.get("tip", base), float)
        col = np.where(top, base, under)
        t = smoothstep(c.get("tip_from", 0.75), 1.0, V)[..., None]
        col = col * (1 - t) + tip * t
        mott = noise((h, cw), 6.0, rng)
        if c.get("spots"):
            # where a finger or a bird has rubbed the wax off: the green
            # under it shows through, glossier
            rub = smoothstep(1.2, 1.8, noise((h, cw), 5.0, rng)) * c["spots"]
        else:
            rub = np.zeros((h, cw))
        f = (c.get("farina", 0.0) * (1.0 - 0.45 * V) * np.where(top[..., 0], 1.0, 1.35) * (1 - rub))[..., None]
        col = col * (1 - f) + FARINA * np.clip(f, 0, 1)
        if c.get("streak"):
            lines = noise((h, cw), 0.0001, rng)  # white noise...
            lines = np.real(np.fft.ifft(np.fft.fft(lines, axis=0) * np.exp(-2 * (math.pi * 40.0) ** 2 * np.fft.fftfreq(h)[:, None] ** 2), axis=0))
            lines /= lines.std() + 1e-9  # ...drawn out along the part
            col *= (1 + c["streak"] * lines)[..., None]
        col *= (1 + c.get("mottle", 0.05) * mott)[..., None]
        if c.get("speckle"):  # a head of tiny flowers
            col *= (1 + c["speckle"] * noise((h, cw), 0.7, rng))[..., None]
        diff[:, k * cw : (k + 1) * cw] = np.clip(col, 0, 1)
        r0 = c.get("rough", 0.6)
        rough[:, k * cw : (k + 1) * cw] = np.clip(r0 + 0.05 * mott - 0.25 * rub, 0.15, 1.0)
        height[:, k * cw : (k + 1) * cw] = 0.5 * mott + 0.5 * noise((h, cw), 1.5, rng)
    return diff, rough, height


def normal_from_height(height: np.ndarray, strength: float = 0.6) -> np.ndarray:
    """OpenGL-style tangent-space normal map (+Y toward +v)."""
    gy, gx = np.gradient(height)
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return 0.5 + 0.5 * n


def image(name: str, rgb: np.ndarray, colour: bool, tmp: str):
    """A packed PNG image (as Poly Haven's models carry theirs in files)."""
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, -1)
    h, w = rgb.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    rgba = np.concatenate([rgb, np.ones((h, w, 1))], -1).astype(np.float32)
    img.pixels.foreach_set(rgba.ravel())  # rows run bottom to top, as v does
    path = os.path.join(tmp, name + ".png")
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    img = bpy.data.images.load(path)
    img.name = name
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    img.pack()
    return img


def material(mid: str, columns: list[dict], rng, tmp: str, sss: float, sss_scale: float):
    diff, rough, height = atlas(columns, rng)
    m = bpy.data.materials.new(mid)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    nodes, link = nt.nodes, nt.links.new
    for role, pic, colour in (("diff", diff, True), ("rough", rough, False), ("nor", normal_from_height(height), False)):
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = image(f"{mid}_{role}", pic, colour, tmp)
        if role == "diff":
            link(tex.outputs["Color"], bsdf.inputs["Base Color"])
        elif role == "rough":
            link(tex.outputs["Color"], bsdf.inputs["Roughness"])
        else:
            nmap = nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = 0.5
            link(tex.outputs["Color"], nmap.inputs["Color"])
            link(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    # thick, watery leaves: a little light goes through them
    for name, value in (("Subsurface Weight", sss), ("Subsurface Scale", sss_scale), ("Specular IOR Level", 0.4)):
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.75, 0.35)
    return m


# ---- shapes --------------------------------------------------------------------


class Shape:
    """Vertices, faces and per-corner texture coordinates, built up part by
    part. ``col`` picks the atlas column of a part."""

    def __init__(self, ncols: int):
        self.ncols = ncols
        self.V: list[np.ndarray] = []
        self.F: list[tuple] = []
        self.UV: list[tuple] = []
        self.n = 0

    def u(self, col: int, x):
        return (col + 0.04 + 0.92 * np.asarray(x, float)) / self.ncols

    def add(self, verts: np.ndarray, faces: list[tuple], uvs: list[tuple]) -> None:
        self.V.append(np.asarray(verts, float))
        self.F += [tuple(i + self.n for i in f) for f in faces]
        self.UV += uvs
        self.n += len(verts)

    def mesh(self, name: str, mat):
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.concatenate(self.V).tolist(), [], self.F)
        uv = me.uv_layers.new(name="UVMap")
        flat = [c for face in self.UV for corner in face for c in corner]
        uv.data.foreach_set("uv", flat)
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.materials.append(mat)
        me.update()
        return me


def frame(T: np.ndarray, psi: float):
    """Across (Y) and upper-face (N) directions of a part heading along T
    in the vertical plane at azimuth psi."""
    Y = np.array([-math.sin(psi), math.cos(psi), 0.0])
    Y = np.broadcast_to(Y, T.shape)
    N = np.cross(T, Y)
    return Y, N


def centreline(L: float, psi: float, theta) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points along a part of length L starting at the origin, heading at
    azimuth psi and elevation ``theta(s)`` (radians, s from 0 to 1), with
    its tangents; sampled finely, to interpolate from."""
    s = np.linspace(0.0, 1.0, 65)
    th = theta(s)
    T = np.stack([np.cos(th) * math.cos(psi), np.cos(th) * math.sin(psi), np.sin(th)], -1)
    P = np.concatenate([[np.zeros(3)], np.cumsum(0.5 * (T[1:] + T[:-1]) * (L / 64), 0)])
    return s, P, T


def width(shape: str, s):
    s = np.asarray(s, float)
    if shape == "lance":  # dudleya: oblong, widest a third of the way, pointed
        return (0.62 + 0.38 * np.sin(np.minimum(s / 0.35, 1.0) * math.pi / 2)) * np.clip(1 - s**2.2, 0, 1) ** 0.75
    if shape == "spoon":  # stonecrop: narrow at the base, broad and rounded at the end
        return (0.3 + 0.7 * np.sin(np.minimum(s / 0.7, 1.0) * math.pi / 2)) * np.clip(1 - s**5, 0, 1) ** 0.5
    if shape == "strap":  # yucca: a long, even taper to a spine
        return (0.8 + 0.2 * np.minimum(s / 0.1, 1.0)) * np.clip(1 - s**1.25, 0, 1) ** 0.85
    if shape == "oval":  # buckwheat: a stalk, then a broad oval blade
        blade = np.sqrt(np.clip(1 - ((s - 0.62) / 0.38) ** 2, 0, 1))
        return np.maximum(0.07, blade)
    raise ValueError(shape)


def leaf(S: Shape, at, psi: float, theta, L: float, W: float, Th: float, shape: str, col: int, ns: int = 7, nphi: int = 8, top: float = 0.3, keel: float = 1.0, R=None) -> None:
    """A thick leaf: plano-convex in section (``top`` and ``keel`` say how
    far each face bulges, as shares of the thickness), along a curved
    centreline from ``at``; ``theta(s)`` its elevation, ``R`` a rotation
    applied about ``at``."""
    if COARSE:
        ns, nphi = min(ns, 3), min(nphi, 3)
    s_f, P_f, T_f = centreline(L, psi, theta)
    s = (np.arange(ns) / ns) ** 0.9
    P = np.stack([np.interp(s, s_f, P_f[:, i]) for i in range(3)], -1)
    T = np.stack([np.interp(s, s_f, T_f[:, i]) for i in range(3)], -1)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    Y, N = frame(T, psi)
    w = W * width(shape, s)
    th = Th * (1.0 - 0.65 * s)
    phi = np.arange(nphi) / nphi * 2 * math.pi
    c, sn = np.cos(phi), np.sin(phi)
    z = np.where(sn > 0, top * sn, keel * sn)
    ring = P[:, None, :] + (w[:, None] / 2 * c)[..., None] * Y[:, None, :] + (th[:, None] * z)[..., None] * N[:, None, :]
    verts = np.concatenate([ring.reshape(-1, 3), [P_f[0], P_f[-1]]])
    if R is not None:
        verts = verts @ R.T
    verts = verts + np.asarray(at, float)
    base, tipv = ns * nphi, ns * nphi + 1
    faces, uvs = [], []
    uu = lambda j: S.u(col, j / nphi)
    for i in range(ns - 1):
        for j in range(nphi):
            a, b = i * nphi + j, i * nphi + (j + 1) % nphi
            faces.append((a, b, b + nphi, a + nphi))
            uvs.append(((uu(j), s[i]), (uu(j + 1), s[i]), (uu(j + 1), s[i + 1]), (uu(j), s[i + 1])))
    i = ns - 1
    for j in range(nphi):
        a, b = i * nphi + j, i * nphi + (j + 1) % nphi
        faces.append((a, b, tipv))
        uvs.append(((uu(j), s[i]), (uu(j + 1), s[i]), (uu(j + 0.5), 1.0)))
        faces.append(((j + 1) % nphi, j, base))
        uvs.append(((uu(j + 1), 0.0), (uu(j), 0.0), (uu(j + 0.5), 0.0)))
    S.add(verts, faces, uvs)


def tube(S: Shape, P: np.ndarray, r: np.ndarray, col: int, sides: int = 6, cap: bool = True) -> None:
    """A round stalk along the points P with radii r."""
    if COARSE:
        sides = min(sides, 4)
    P = np.asarray(P, float)
    n = len(P)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    ref = np.where(np.abs(T[:, 2:3]) < 0.9, np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
    X = np.cross(T, ref)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Yv = np.cross(T, X)
    phi = np.arange(sides) / sides * 2 * math.pi
    ring = P[:, None, :] + r[:, None, None] * (np.cos(phi)[None, :, None] * X[:, None, :] + np.sin(phi)[None, :, None] * Yv[:, None, :])
    verts = np.concatenate([ring.reshape(-1, 3), [P[-1]]])
    v = np.linspace(0, 1, n)
    faces, uvs = [], []
    uu = lambda j: S.u(col, j / sides)
    for i in range(n - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            faces.append((a, b, b + sides, a + sides))
            uvs.append(((uu(j), v[i]), (uu(j + 1), v[i]), (uu(j + 1), v[i + 1]), (uu(j), v[i + 1])))
    if cap:
        tipv = n * sides
        i = n - 1
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            faces.append((a, b, tipv))
            uvs.append(((uu(j), 1.0), (uu(j + 1), 1.0), (uu(j + 0.5), 1.0)))
    S.add(verts, faces, uvs)


def blob(S: Shape, at, radii, col: int, rng, bumps: float = 0.0, axis=None, nu: int = 8, nv: int = 5) -> None:
    """A small lumpy ellipsoid: a seed capsule, a flower, a flower head.
    Its third radius lies along ``axis`` (default up)."""
    if COARSE:
        nu, nv = min(nu, 5), min(nv, 3)
    # one draw from the plant's generator, whatever the detail, so that both
    # levels of detail are the same plant
    lumps = np.random.default_rng(int(rng.integers(1 << 31)) if rng is not None else 7)
    rx, ry, rz = radii
    th = np.linspace(0, math.pi, nv + 1)[1:-1]  # from the top down
    ph = np.arange(nu) / nu * 2 * math.pi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1).reshape(-1, 3)
    d = np.concatenate([[[0, 0, 1.0]], d, [[0, 0, -1.0]]])
    k = 1.0 + bumps * lumps.uniform(-1, 1, len(d))
    pts = d * np.array([rx, ry, rz]) * k[:, None]
    if axis is not None:
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        vx = np.cross([0, 0, 1.0], a)
        c = float(a[2])
        if np.linalg.norm(vx) < 1e-9:
            R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            K = np.array([[0, -vx[2], vx[1]], [vx[2], 0, -vx[0]], [-vx[1], vx[0], 0]])
            R = np.eye(3) + K + K @ K / (1 + c)
        pts = pts @ R.T
    pts = pts + np.asarray(at, float)
    north, south = 0, len(d) - 1
    rows = len(th)
    idx = lambda i, j: 1 + i * nu + (j % nu)
    uu = lambda j: S.u(col, j / nu)
    vv = lambda i: 1.0 - (i + 1) / nv
    faces, uvs = [], []
    for j in range(nu):
        faces.append((north, idx(0, j), idx(0, j + 1)))
        uvs.append(((uu(j + 0.5), 1.0), (uu(j), vv(0)), (uu(j + 1), vv(0))))
        for i in range(rows - 1):
            faces.append((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)))
            uvs.append(((uu(j), vv(i)), (uu(j), vv(i + 1)), (uu(j + 1), vv(i + 1)), (uu(j + 1), vv(i))))
        faces.append((idx(rows - 1, j), south, idx(rows - 1, j + 1)))
        uvs.append(((uu(j), vv(rows - 1)), (uu(j + 0.5), 0.0), (uu(j + 1), vv(rows - 1))))
    S.add(pts, faces, uvs)


def tilt(dx: float, dy: float) -> np.ndarray:
    """Rotation turning +Z toward the plan direction (dx, dy) by its length
    in radians."""
    ang = math.hypot(dx, dy)
    if ang < 1e-9:
        return np.eye(3)
    ax = np.array([-dy, dx, 0.0]) / ang
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def arc(start, direction, length: float, bend: float, n: int = 8) -> np.ndarray:
    """Points along a stalk that leaves ``start`` along ``direction`` and
    bends toward the vertical by ``bend`` radians over its length (negative
    droops)."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    el0 = math.asin(np.clip(d[2], -1, 1))
    az = math.atan2(d[1], d[0])
    s = np.linspace(0, 1, n)
    el = el0 + bend * s
    T = np.stack([np.cos(el) * math.cos(az), np.cos(el) * math.sin(az), np.sin(el)], -1)
    P = np.concatenate([[np.zeros(3)], np.cumsum(0.5 * (T[1:] + T[:-1]) * (length / (n - 1)), 0)])
    return P + np.asarray(start, float)


# ---- the plants ------------------------------------------------------------------


def rosette(S: Shape, rng, at, D: float, n: int, cols: dict, R=None, *, ratio: float, thick: float, elev=(6.0, 72.0), bend=(-14.0, 12.0), dead: int = 0, ns: int = 7, nphi: int = 8, shape: str = "lance", stem: float = 0.12) -> None:
    """A dudleya or stonecrop rosette of ``n`` leaves, ``D`` across, outer
    leaves long and spreading, inner ones short and upright, each turned
    from the last by the golden angle. The first ``dead`` are dry, drooping
    leaves at the bottom. ``cols``: atlas column for young, mature, old and
    dead leaves."""
    R = np.eye(3) if R is None else R
    psi0 = rng.uniform(0, 2 * math.pi)
    # in the coarse copy a tiny rosette (a stonecrop's) is one lumpy dome:
    # its leaves are still drawn from the generator, so the plants match
    dome = COARSE and D < 0.05
    for k in range(n):
        f = k / max(1, n - 1)  # 0 outer, 1 inner
        psi = psi0 + k * GOLDEN + rng.normal(0, 0.06)
        L = D * (0.52 - 0.36 * f) * rng.uniform(0.9, 1.1)
        e0 = math.radians(elev[0] + (elev[1] - elev[0]) * f**1.1 + rng.normal(0, 4))
        b = math.radians(bend[0] + (bend[1] - bend[0]) * f + rng.normal(0, 4))
        Wd, Th, col = L * ratio, L * ratio * thick, cols["young"] if f > 0.7 else cols["mature"] if f > 0.35 else cols["old"]
        if k < dead:
            e0, b, Wd, Th, col = math.radians(rng.uniform(-8, 4)), math.radians(rng.uniform(-30, -10)), Wd * 0.7, Th * 0.35, cols["dead"]
        theta = lambda s, e0=e0, b=b: e0 + b * s**1.3
        # leaves stand on a short stem: outer ones lowest and furthest out
        r0 = stem * D * 0.5 * (1 - f)
        base = np.array([r0 * math.cos(psi), r0 * math.sin(psi), 0.18 * D * f])
        if not dome:
            leaf(S, R @ base + np.asarray(at, float), psi, theta, L, Wd, Th, shape, col, ns=ns, nphi=nphi, R=R)
    if dome:
        blob(S, np.asarray(at, float) + R @ np.array([0, 0, 0.04 * D]), (0.4 * D, 0.4 * D, 0.2 * D), cols["mature"], None, 0.15, axis=R[:, 2], nu=5, nv=3)


def flower_stalk(S: Shape, rng, start, direction, length: float, cols: dict, flowers: bool, bracts: int = 4) -> None:
    """A dudleya's flower stalk: rising from among the leaves, red, with
    small clasping leaves, ending in a few short branches of star-shaped
    flowers (or, gone over, dry seed heads)."""
    P = arc(start, direction, length, rng.uniform(0.15, 0.4), 9)
    stalk_col = cols["stalk"] if flowers else cols["dry"]
    tube(S, P, np.linspace(0.0032, 0.0016, len(P)), stalk_col, sides=6)
    for i in range(bracts):
        t = 0.15 + 0.6 * i / max(1, bracts - 1)
        q = P[int(t * (len(P) - 1))]
        psi = rng.uniform(0, 2 * math.pi)
        leaf(S, q, psi, lambda s: math.radians(35) + 0.2 * s, 0.018, 0.008, 0.003, "lance", stalk_col, ns=3, nphi=5)
    top, d = P[-1], P[-1] - P[-2]
    for _ in range(rng.integers(2, 4)):
        br = d / np.linalg.norm(d) + rng.normal(0, 0.6, 3) * np.array([1, 1, 0.3])
        Q = arc(top, br, rng.uniform(0.025, 0.05), -0.6, 4)
        tube(S, Q, np.linspace(0.0014, 0.0009, len(Q)), stalk_col, sides=4, cap=False)
        for j in range(rng.integers(3, 6)):
            q = Q[min(len(Q) - 1, 1 + j * (len(Q) - 1) // 4)] + rng.normal(0, 0.003, 3)
            if flowers:
                blob(S, q, (0.0055, 0.0055, 0.0032), cols["flower"], rng, 0.25, axis=(0, 0, 1), nu=5, nv=3)
            else:
                blob(S, q, (0.0035, 0.0035, 0.0045), cols["dry"], rng, 0.2, nu=5, nv=3)


def dudleya(mid: str, rng, variant: int, *, green: bool) -> Shape:
    """A clump of rosettes. Bluff lettuce: 1 to 9 rosettes 6 to 14 cm
    across, of 20 to 30 thick, pointed leaves; sea lettuce: 3 to 14, up to
    20 cm, narrower leaves, more upright."""
    S = Shape(8)
    cols = {"young": 0, "mature": 1, "old": 2, "dead": 3, "stalk": 4, "flower": 5, "dry": 6}
    count = [1, 3, 5, 7, 9, 4][variant] if not green else [3, 6, 9, 12, 14, 5][variant]
    D0 = 0.11 if not green else 0.16
    placed: list[tuple[np.ndarray, float]] = []
    for k in range(count):
        D = D0 * rng.uniform(0.6, 1.25) * (1.0 if k == 0 else rng.uniform(0.7, 1.0))
        for _ in range(60):
            r = 0.0 if k == 0 else rng.uniform(0.3, 1.0) * D0 * 0.4 * math.sqrt(count)
            a = rng.uniform(0, 2 * math.pi)
            p = np.array([r * math.cos(a), r * math.sin(a), 0.0])
            if all(np.linalg.norm(p[:2] - q[:2]) > 0.36 * (D + E) for q, E in placed):
                break
        placed.append((p, D))
        # rosettes at the edge of a clump lean outward
        lean = 0.0 if r < 1e-6 else rng.uniform(0.15, 0.45)
        R = tilt(lean * math.cos(a), lean * math.sin(a)) @ tilt(*rng.normal(0, 0.06, 2))
        p = p + np.array([0, 0, 0.004 + 0.03 * D * (lean > 0)])
        if green:
            rosette(S, rng, p, D, int(rng.integers(34, 48)), cols, R, ratio=0.26, thick=0.6, elev=(18, 80), bend=(-8, 8), dead=int(rng.integers(1, 4)))
        else:
            rosette(S, rng, p, D, int(rng.integers(24, 34)), cols, R, ratio=0.42, thick=0.55, elev=(10, 74), bend=(-12, 12), dead=int(rng.integers(2, 6)))
        if not green and rng.random() < (0.35 if variant < 5 else 0.9):
            # flower stalks from among the lower leaves, in bloom or gone over
            a2 = rng.uniform(0, 2 * math.pi)
            start = p + R @ np.array([0.18 * D * math.cos(a2), 0.18 * D * math.sin(a2), 0.04 * D])
            flower_stalk(S, rng, start, (0.6 * math.cos(a2), 0.6 * math.sin(a2), 1.0), rng.uniform(0.10, 0.20), cols, rng.random() < 0.55)
    return S


DUDLEYA_FARINOSA = [
    {"base": (0.62, 0.70, 0.58), "tip": (0.70, 0.60, 0.52), "tip_from": 0.7, "farina": 0.28, "spots": 0.6, "rough": 0.72},  # young
    {"base": (0.56, 0.65, 0.52), "tip": (0.68, 0.40, 0.36), "tip_from": 0.62, "farina": 0.24, "spots": 0.7, "rough": 0.72},  # mature, red-tipped in the sun
    {"base": (0.72, 0.68, 0.48), "tip": (0.66, 0.34, 0.28), "tip_from": 0.45, "farina": 0.15, "spots": 0.5, "rough": 0.7},  # old, yellowing and flushed red
    {"base": (0.58, 0.48, 0.36), "tip": (0.42, 0.32, 0.25), "tip_from": 0.5, "mottle": 0.12, "rough": 0.88},  # dead, papery
    {"base": (0.66, 0.36, 0.32), "farina": 0.2, "rough": 0.6},  # flower stalk
    {"base": (0.93, 0.88, 0.52), "tip": (0.95, 0.90, 0.62), "rough": 0.55},  # flowers, pale yellow
    {"base": (0.55, 0.42, 0.31), "mottle": 0.1, "rough": 0.85},  # dried stalk and seed heads
    {"base": (0.5, 0.5, 0.5)},
]
DUDLEYA_CAESPITOSA = [
    {"base": (0.50, 0.62, 0.42), "tip": (0.55, 0.55, 0.40), "farina": 0.18, "spots": 0.4, "rough": 0.55},
    {"base": (0.44, 0.57, 0.38), "tip": (0.62, 0.40, 0.34), "tip_from": 0.7, "farina": 0.14, "spots": 0.4, "rough": 0.55},
    {"base": (0.60, 0.60, 0.40), "tip": (0.62, 0.36, 0.28), "tip_from": 0.5, "farina": 0.08, "rough": 0.6},
    {"base": (0.56, 0.47, 0.35), "tip": (0.40, 0.31, 0.24), "tip_from": 0.5, "mottle": 0.12, "rough": 0.88},
    {"base": (0.62, 0.38, 0.32), "rough": 0.6},
    {"base": (0.95, 0.88, 0.45), "rough": 0.55},
    {"base": (0.55, 0.42, 0.31), "mottle": 0.1, "rough": 0.85},
    {"base": (0.5, 0.5, 0.5)},
]


def yucca(mid: str, rng, variant: int) -> Shape:
    """Chaparral yucca: a dense ball of 120 to 200 stiff, narrow leaves (to
    90 cm long, 1 to 2.5 cm wide, each ending in a hard brown spine),
    pointing every way from straight up to down at the ground. It blooms
    once, in spring, on a stalk 2 to 4 m tall, and then dies: by late summer
    the ones that bloomed hold up a dry stalk of seed capsules above a
    rosette going grey-brown."""
    S = Shape(8)
    cols = {"young": 0, "mature": 1, "old": 2, "dead": 3, "stalk": 4, "capsule": 5}
    size = [0.75, 0.95, 1.15, 1.0, 0.9][variant]
    bloomed = variant >= 3
    n = int(rng.integers(130, 190) * (0.75 + 0.25 * size))
    centre = np.array([0.0, 0.0, 0.18 * size])
    # the short, thick trunk the ball sits on, sheathed in old leaf bases
    tube(S, np.array([[0, 0, -0.02], [0, 0, 0.5 * centre[2]], centre]), np.array([0.075, 0.07, 0.05]) * size, cols["dead"], sides=7)
    for k in range(n):
        f = k / (n - 1)  # 0 lowest, 1 the upright middle
        psi = k * GOLDEN + rng.normal(0, 0.05)
        el = math.radians(-24 + 112 * f**0.8 + rng.normal(0, 6))
        el = min(el, math.radians(89))
        L = 0.62 * size * rng.uniform(0.8, 1.1) * (1 - 0.35 * f**3)
        W = rng.uniform(0.015, 0.024) * size**0.5
        if bloomed:
            col = cols["dead"] if f < 0.45 or rng.random() < 0.3 else cols["old"]
        else:
            col = cols["dead"] if f < 0.08 and rng.random() < 0.6 else cols["old"] if f < 0.3 else cols["mature"] if f < 0.8 else cols["young"]
        droop = math.radians(-6 if col != cols["dead"] else -22)
        r0 = 0.05 * size * (1 - f)
        at = centre + np.array([r0 * math.cos(psi), r0 * math.sin(psi), -0.06 * size * (1 - f)])
        # the lowest leaves rest their tips on the ground, not through it
        el = max(el, math.asin(max(-1.0, -(at[2] - 0.02) / L)) - droop * 0.6)
        leaf(S, at, psi, lambda s, el=el, d=droop: el + d * s, L, W, W * 0.5, "strap", col, ns=5, nphi=4, top=0.12, keel=1.0)
    if bloomed:
        H = rng.uniform(2.2, 3.4) * size
        lean = rng.normal(0, 0.05, 2)
        P = arc(centre, (lean[0], lean[1], 1.0), H, 0.0, 12)
        tube(S, P, np.linspace(0.04, 0.008, len(P)) * size**0.5, cols["stalk"], sides=8)
        # the panicle: short side branches up the top half, each with a few
        # three-lobed capsules split open
        nb = int(rng.integers(34, 52))
        for i in range(nb):
            t = 0.42 + 0.55 * i / nb
            q = P[0] + (P[-1] - P[0]) * t
            a = i * GOLDEN
            out = np.array([math.cos(a), math.sin(a), rng.uniform(0.7, 1.4)])
            blen = rng.uniform(0.08, 0.22) * (1.15 - t)
            Q = arc(q, out, blen, 0.3, 4)
            tube(S, Q, np.linspace(0.006, 0.003, len(Q)), cols["stalk"], sides=4, cap=False)
            for j in range(int(rng.integers(2, 5))):
                c = Q[min(len(Q) - 1, 1 + j)] + rng.normal(0, 0.008, 3)
                blob(S, c, (0.016, 0.016, 0.026), cols["capsule"], rng, 0.18, axis=out + np.array([0, 0, 1.0]), nu=6, nv=4)
    return S


HESPEROYUCCA = [
    {"base": (0.56, 0.64, 0.62), "tip": (0.36, 0.26, 0.18), "tip_from": 0.93, "streak": 0.06, "farina": 0.10, "rough": 0.5},  # young, blue-grey
    {"base": (0.55, 0.62, 0.57), "tip": (0.34, 0.25, 0.17), "tip_from": 0.92, "streak": 0.07, "farina": 0.06, "rough": 0.5},  # grey-green
    {"base": (0.62, 0.62, 0.50), "tip": (0.38, 0.27, 0.18), "tip_from": 0.85, "streak": 0.09, "rough": 0.6},  # older, yellowing
    {"base": (0.64, 0.56, 0.43), "tip": (0.45, 0.36, 0.27), "tip_from": 0.6, "streak": 0.12, "mottle": 0.1, "rough": 0.85},  # dead, straw and grey
    {"base": (0.60, 0.51, 0.39), "streak": 0.15, "mottle": 0.1, "rough": 0.8},  # dry stalk
    {"base": (0.44, 0.35, 0.27), "under": (0.66, 0.58, 0.46), "mottle": 0.15, "rough": 0.8},  # capsules, dark outside, pale where split
    {"base": (0.5, 0.5, 0.5)},
    {"base": (0.5, 0.5, 0.5)},
]


def sedum(mid: str, rng, variant: int) -> Shape:
    """Pacific stonecrop: a mat 15 to 40 cm across of tiny rosettes (1 to 3
    cm, a dozen spoon-shaped leaves each), blue-grey with a bloom, the outer
    leaves flushed purple-red in the sun."""
    S = Shape(4)
    cols = {"young": 0, "mature": 0, "old": 1, "dead": 2}
    Rm = [0.07, 0.09, 0.11, 0.13, 0.08][variant]
    pts: list[np.ndarray] = []
    for _ in range(4000):
        r = Rm * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        p = np.array([r * math.cos(a) * 1.0, r * math.sin(a) * rng.uniform(0.7, 1.0), 0.0])
        D = rng.uniform(0.022, 0.04) * (1.1 - 0.35 * r / Rm)
        if all(np.linalg.norm(p[:2] - q[:2]) > 0.38 * (D + E) for q, E in pts):
            pts.append((p, D))
        if len(pts) > 110:
            break
    for p, D in pts:
        p = p + np.array([0, 0, 0.003])
        R = tilt(*rng.normal(0, 0.15, 2))
        rosette(S, rng, p, D, int(rng.integers(10, 15)), cols, R, ratio=0.6, thick=0.5, elev=(12, 66), bend=(14, 26), dead=int(rng.integers(0, 2)), ns=3, nphi=5, shape="spoon", stem=0.05)
    return S


SEDUM = [
    {"base": (0.40, 0.54, 0.54), "tip": (0.50, 0.46, 0.52), "farina": 0.16, "spots": 0.3, "rough": 0.62},  # blue-grey
    {"base": (0.44, 0.34, 0.42), "tip": (0.56, 0.26, 0.32), "tip_from": 0.4, "farina": 0.12, "rough": 0.62},  # purple-red in the sun
    {"base": (0.50, 0.40, 0.33), "mottle": 0.12, "rough": 0.85},
    {"base": (0.5, 0.5, 0.5)},
]


def buckwheat(mid: str, rng, variant: int) -> Shape:
    """Coast buckwheat: a low mound (30 to 60 cm) of woody branchlets, each
    ending in a tuft of oval leaves, grey-green above and white-woolly
    beneath; leafless stalks hold round heads of tiny flowers, white to
    pink in summer and rust-brown as they age."""
    S = Shape(8)
    cols = {"leaf": 0, "old": 1, "stalk": 2, "white": 3, "pink": 4, "rust": 5, "brown": 6}
    Rm = [0.17, 0.22, 0.27, 0.2][variant]
    tips = int(14 + 50 * Rm)
    for k in range(tips):
        a = k * GOLDEN + rng.normal(0, 0.1)
        r = Rm * math.sqrt((k + 0.5) / tips) * rng.uniform(0.75, 1.0)
        h = 0.45 * Rm * math.sqrt(max(0.0, 1 - (r / Rm) ** 2)) + 0.02
        p = np.array([r * math.cos(a), r * math.sin(a), h])
        out = r / Rm
        R = tilt(0.8 * out * math.cos(a), 0.8 * out * math.sin(a))
        # a woody branchlet up to the tuft from the crown
        root = np.array([0.25 * p[0], 0.25 * p[1], -0.01])
        tube(S, root + (p - root) * np.linspace(0, 1, 4)[:, None], np.linspace(0.005, 0.0025, 4), cols["stalk"], sides=4)
        for j in range(int(rng.integers(7, 12))):
            psi = rng.uniform(0, 2 * math.pi)
            L = rng.uniform(0.035, 0.055)
            col = cols["old"] if rng.random() < 0.2 else cols["leaf"]
            leaf(S, p, psi, lambda s, e=math.radians(rng.uniform(15, 60)): e - 0.7 * s, L, L * 0.5, 0.003, "oval", col, ns=6, nphi=6, top=0.5, keel=0.5, R=R)
    # flower stalks, 15 to 35 cm, with one to three heads
    for k in range(int(rng.integers(16, 30) * Rm / 0.22)):
        a = rng.uniform(0, 2 * math.pi)
        r = Rm * 0.7 * math.sqrt(rng.random())
        start = np.array([r * math.cos(a), r * math.sin(a), 0.25 * Rm])
        P = arc(start, (math.cos(a) * 0.7 * r / Rm + rng.normal(0, 0.15), math.sin(a) * 0.7 * r / Rm + rng.normal(0, 0.15), 1.0), rng.uniform(0.10, 0.24), -0.25, 6)
        tube(S, P, np.linspace(0.0018, 0.0012, len(P)), cols["stalk"], sides=5)
        age = rng.random()
        col = cols["white"] if age < 0.15 else cols["pink"] if age < 0.45 else cols["rust"] if age < 0.85 else cols["brown"]
        for j in range(int(rng.integers(1, 4))):
            q = P[-1] + (rng.normal(0, 0.012, 3) * np.array([1, 1, 0.4]) if j else 0)
            rr = rng.uniform(0.009, 0.015)
            blob(S, q, (rr, rr, rr * 0.9), col, rng, 0.1, nu=8, nv=5)
    return S


ERIOGONUM = [
    {"base": (0.50, 0.57, 0.44), "under": (0.80, 0.80, 0.76), "farina": 0.12, "rough": 0.75},  # leaf: grey-green, white-woolly beneath
    {"base": (0.58, 0.52, 0.36), "under": (0.76, 0.72, 0.64), "rough": 0.8},  # old leaf
    {"base": (0.56, 0.52, 0.42), "rough": 0.7},  # stalk
    {"base": (0.86, 0.84, 0.80), "mottle": 0.06, "speckle": 0.3, "rough": 0.8},  # heads in flower, white: tiny flowers, so speckled
    {"base": (0.80, 0.68, 0.66), "mottle": 0.06, "speckle": 0.3, "rough": 0.8},  # pink
    {"base": (0.58, 0.40, 0.31), "mottle": 0.06, "speckle": 0.3, "rough": 0.85},  # rust
    {"base": (0.46, 0.35, 0.28), "mottle": 0.06, "speckle": 0.3, "rough": 0.9},  # dry brown
    {"base": (0.5, 0.5, 0.5)},
]

# id: (builder, atlas, variants, subsurface weight and scale, triangles a
# variant may keep in the web copies)
PLANTS = {
    "dudleya_farinosa": (lambda m, r, v: dudleya(m, r, v, green=False), DUDLEYA_FARINOSA, 6, 0.25, 0.006, 2500),
    "dudleya_caespitosa": (lambda m, r, v: dudleya(m, r, v, green=True), DUDLEYA_CAESPITOSA, 6, 0.25, 0.008, 2500),
    "hesperoyucca_whipplei": (yucca, HESPEROYUCCA, 5, 0.08, 0.01, 2500),
    "sedum_spathulifolium": (sedum, SEDUM, 5, 0.25, 0.003, 2500),
    "eriogonum_latifolium": (buckwheat, ERIOGONUM, 4, 0.05, 0.005, 2500),
}


def build(mid: str, seed: int = 0) -> list:
    """The collections ``mid``_LOD0 (fine, for the renders) and ``mid``_LOD1
    (coarse, for the web copies), in the current file."""
    global COARSE
    make, columns, variants, sss, sss_scale, budget = PLANTS[mid]
    tmp = tempfile.mkdtemp(prefix="aw_natives_")
    mat = material(mid, columns, np.random.default_rng(seed), tmp, sss, sss_scale)
    out = []
    for lod in (0, 1):
        COARSE = lod == 1
        rng = np.random.default_rng(seed + sum(map(ord, mid)))
        coll = bpy.data.collections.new(f"{mid}_LOD{lod}")
        coll["aw_kind"] = "shrub"
        coll["aw_budget"] = budget
        for v in range(variants):
            S = make(mid, rng, v)
            name = f"{mid}_{v:02d}_LOD{lod}"
            coll.objects.link(bpy.data.objects.new(name, S.mesh(name, mat)))
        out.append(coll)
    COARSE = False
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in PLANTS:
        print(f"usage: nativeplants.py ID OUT.blend  (ID one of {', '.join(PLANTS)})", file=sys.stderr)
        return 2
    mid, out = argv
    bpy.ops.wm.read_factory_settings(use_empty=True)
    colls = build(mid)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    bpy.data.libraries.write(out, set(colls), compress=True)
    for coll in colls:
        tris = [sum(len(p.vertices) - 2 for p in o.data.polygons) for o in coll.objects]
        print(f"[natives] {coll.name}: {len(tris)} variants, {min(tris)} to {max(tris)} triangles", flush=True)
    print(f"[natives] -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
