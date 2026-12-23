"""Furniture, as plain meshes: every piece is drawn here, to its own size,
from a few turned, bent, padded and swept parts.

Each piece stands on z = 0 round its own origin, its front toward +Y (a
chair's sitter looks along +Y), in metres. A piece is one mesh whose faces
carry the index of a role ("wood", "seat", ...); ``PIECES`` lists every
piece's roles in that order, and the spec says which material each role is
finished in. Wood carries its own UVs, the grain (the texture's U) running
along each part, so a leg's grain climbs the leg and a table top's runs its
length.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence

import numpy as np

from architectworks.geom.mesh import Mesh, Vec2, Vec3, box_uvs, merge

TAU = 2 * math.pi
IN = 0.0254


# ---- finishing: grain, turning, moving ------------------------------------------


def grained(mesh: Mesh, axis: int, shift: Vec2 = (0.0, 0.0)) -> Mesh:
    """UVs in metres with the wood's grain (U) along ``axis`` (0, 1 or 2) of
    the part as it now lies; ``shift`` starts it elsewhere on the board."""
    from architectworks.geom.mesh import face_normal

    out = []
    for f in mesh.faces:
        n = [abs(c) for c in face_normal(mesh, f)]
        order = sorted(range(3), key=lambda k: -n[k])
        rest = [k for k in range(3) if k != order[0]]
        u = axis if axis in rest else rest[0]
        v = next(k for k in rest if k != u)
        out.append([(mesh.verts[i][u] + shift[0], mesh.verts[i][v] + shift[1]) for i in f])
    mesh.uv = out
    return mesh


def _shift(k: int) -> Vec2:
    """A different stretch of board for each part, the same every time."""
    r = random.Random(1000 + k)
    return r.uniform(0.0, 1.0), r.uniform(0.0, 1.0)


def move(mesh: Mesh, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Mesh:
    return mesh.transformed(lambda p: (p[0] + x, p[1] + y, p[2] + z))


def turn(mesh: Mesh, deg: float, axis: str = "z", at: Vec3 = (0.0, 0.0, 0.0)) -> Mesh:
    """Turned ``deg`` about an axis through ``at``, right-handed."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]

    def fn(p: Vec3) -> Vec3:
        q = list(p)
        a, b = p[i] - at[i], p[j] - at[j]
        q[i], q[j] = at[i] + a * c - b * s, at[j] + a * s + b * c
        return (q[0], q[1], q[2])

    return mesh.transformed(fn)


def stretch(mesh: Mesh, fx: float = 1.0, fy: float = 1.0, fz: float = 1.0) -> Mesh:
    return mesh.transformed(lambda p: (p[0] * fx, p[1] * fy, p[2] * fz))


def mirrored(mesh: Mesh) -> Mesh:
    """The other hand of a piece, across x = 0."""
    return mesh.transformed(lambda p: (-p[0], p[1], p[2])).flipped()


def leaned(mesh: Mesh, deg: float) -> Mesh:
    """A cushion or pillow that lies flat, stood up behind a sitter: its
    face toward +Y, and its top ``deg`` further back than its foot."""
    return turn(mesh, deg - 90.0, "x")


def _facing(mesh: Mesh, axis: int, sign: int) -> tuple[np.ndarray, np.ndarray]:
    """The side of a mesh that looks up (``sign`` 1) or down ``axis``: its
    triangles, and their corners thinned to the outermost in each 8 mm."""
    v = np.array(mesh.verts)
    tri = v[np.array([(f[0], f[i], f[i + 1]) for f in mesh.faces for i in range(1, len(f) - 1)])]
    i, j = (axis + 1) % 3, (axis + 2) % 3
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    tri = tri[sign * (e1[:, i] * e2[:, j] - e1[:, j] * e2[:, i]) > 1e-10]
    pts = tri.reshape(-1, 3)
    pts = pts[np.argsort(-sign * pts[:, axis], kind="stable")]
    _, first = np.unique(np.round(pts[:, (i, j)] / 0.008).astype(int), axis=0, return_index=True)
    return tri, pts[first]


def _reach(points: np.ndarray, tri: np.ndarray, axis: int, sign: int) -> np.ndarray:
    """Where the line through each point along ``axis`` meets the triangles:
    the crossing furthest toward ``sign``; NaN where it misses."""
    i, j = (axis + 1) % 3, (axis + 2) % 3
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = e1[:, i] * e2[:, j] - e1[:, j] * e2[:, i]
    dx, dy = points[:, None, i] - tri[None, :, 0, i], points[:, None, j] - tri[None, :, 0, j]
    s, t = (dx * e2[:, j] - dy * e2[:, i]) / area, (dy * e1[:, i] - dx * e1[:, j]) / area
    at = sign * (tri[:, 0, axis] + s * e1[:, axis] + t * e2[:, axis])
    out = np.where((s >= 0) & (t >= 0) & (s + t <= 1), at, -np.inf).max(1, initial=-np.inf)
    return np.where(np.isfinite(out), sign * out, np.nan)


def _settle(mesh: Mesh, on: Sequence[Mesh], axis: int, sink: float) -> Mesh:
    """Slid along ``axis``, toward its lower end, until the mesh meets what
    is there, and ``sink`` further, for the give in it."""
    tri, pts = _facing(mesh, axis, -1)
    across = [(axis + 1) % 3, (axis + 2) % 3]
    lo, hi = pts[:, across].min(0), pts[:, across].max(0)
    gaps = []
    for other in on:
        t, q = _facing(other, axis, 1)
        t = t[((t[:, :, across].max(1) >= lo) & (t[:, :, across].min(1) <= hi)).all(1)]
        q = q[((q[:, across] >= lo) & (q[:, across] <= hi)).all(1)]
        gaps += [pts[:, axis] - _reach(pts, t, axis, 1), _reach(q, tri, axis, -1) - q[:, axis]]
    gap = np.concatenate(gaps)
    gap = gap[np.isfinite(gap)]
    if not len(gap):
        raise ValueError("nothing there to rest on")
    by = [0.0, 0.0, 0.0]
    by[axis] = -float(gap.min()) - sink
    return move(mesh, *by)


def propped(mesh: Mesh, seat: Sequence[Mesh], back: Sequence[Mesh], sink: float = 0.006) -> Mesh:
    """Set down on ``seat`` and leaned against ``back`` (which is behind it,
    toward -Y), touching both."""
    for _ in range(3):  # a crowned seat is lower toward the back, so by turns
        mesh = _settle(_settle(mesh, seat, 2, sink), back, 1, sink)
    return mesh


def role(mesh: Mesh, index: int) -> Mesh:
    mesh.face_mat = [index] * len(mesh.faces)
    return mesh


def bent(mesh: Mesh, radius: float, depth: float) -> Mesh:
    """A straight piece (back at y = -depth / 2) bent round so that its back
    follows a wall of ``radius`` whose centre is in front of it. The origin
    becomes that centre; the middle of the piece stands at (0, -radius)."""
    mid = radius - depth / 2

    def fn(p: Vec3) -> Vec3:
        rho = radius - (p[1] + depth / 2)
        th = -math.pi / 2 + p[0] / mid
        return rho * math.cos(th), rho * math.sin(th), p[2]

    return mesh.transformed(fn)


# ---- parts ------------------------------------------------------------------------


def rbox(w: float, d: float, h: float, r: float, corner: int = 3, div: tuple[int, int, int] = (1, 1, 1), deform: Callable[[np.ndarray], np.ndarray] | None = None) -> Mesh:
    """A box with every edge rounded to ``r``, centred in plan, from z = 0 to
    ``h``. ``div`` splits its flat faces; ``deform`` then moves the points
    (an array of them, z measured from the middle of the box)."""
    half = (w / 2, d / 2, h / 2)
    r = min(r, *half)
    ticks = []
    for a, n in zip(half, div):
        inner = np.linspace(-(a - r), a - r, n + 1) if a - r > 1e-9 else np.array([0.0])
        edge = [a - r + r * math.tan(math.pi / 4 * i / corner) for i in range(1, corner + 1)]
        ticks.append([-e for e in reversed(edge)] + list(inner) + edge)
    index: dict[tuple[int, int, int], int] = {}
    pts: list[Vec3] = []

    def vid(key: tuple[int, int, int]) -> int:
        if key not in index:
            index[key] = len(pts)
            pts.append((ticks[0][key[0]], ticks[1][key[1]], ticks[2][key[2]]))
        return index[key]

    faces = []
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        for end in (0, len(ticks[k]) - 1):
            for i in range(len(ticks[a]) - 1):
                for j in range(len(ticks[b]) - 1):
                    quad = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        key = [0, 0, 0]
                        key[k], key[a], key[b] = end, i + di, j + dj
                        quad.append(vid((key[0], key[1], key[2])))
                    faces.append(tuple(quad if end else reversed(quad)))
    p = np.array(pts)
    lim = np.array(half) - r
    inner_p = np.clip(p, -lim, lim)
    out = p - inner_p
    p = inner_p + r * out / np.linalg.norm(out, axis=1, keepdims=True)
    if deform is not None:
        p = deform(p)
    p[:, 2] += h / 2
    return Mesh([tuple(map(float, v)) for v in p], faces, [0] * len(faces))


def lathe(profile: Sequence[Vec2], segments: int = 48, wobble: float = 0.0, seed: int = 0) -> Mesh:
    """A turned part: (radius, z) points going up the outside, starting and
    ending on the axis (or, off it, closing back on themselves)."""
    prof = [(0.0 if r < 1e-9 else r, z) for r, z in profile]
    on_axis = prof[0][0] == 0.0 and prof[-1][0] == 0.0
    rng = random.Random(seed)
    waves = [(k, rng.uniform(0.3, 1.0) * wobble, rng.uniform(0, TAU)) for k in (2, 3, 5)]

    def ring(r: float, z: float) -> list[Vec3]:
        out = []
        for j in range(segments):
            t = TAU * j / segments
            rr = r * (1.0 + sum(a * math.cos(k * t + ph + 2.0 * z) for k, a, ph in waves))
            out.append((rr * math.cos(t), rr * math.sin(t), z))
        return out

    verts: list[Vec3] = []
    rows: list[list[int]] = []
    for r, z in ((float(r), float(z)) for r, z in prof):
        if r == 0.0:
            rows.append([len(verts)])
            verts.append((0.0, 0.0, z))
        else:
            rows.append(list(range(len(verts), len(verts) + segments)))
            verts.extend(ring(r, z))
    faces: list[tuple[int, ...]] = []
    pairs = list(zip(rows, rows[1:])) + ([] if on_axis else [(rows[-1], rows[0])])
    for a, b in pairs:
        for j in range(segments):
            k = (j + 1) % segments
            if len(a) == 1 and len(b) == 1:
                break
            if len(a) == 1:
                faces.append((a[0], b[k], b[j]))
            elif len(b) == 1:
                faces.append((a[j], a[k], b[0]))
            else:
                faces.append((a[j], a[k], b[k], b[j]))
    m = Mesh(verts, faces, [0] * len(faces)).oriented_outward()
    return m


def tube(path: Sequence[Vec3], radius: float | Sequence[float], segments: int = 20, flat: float = 1.0, square: float = 2.0, closed: bool = False, up: Vec3 | None = None) -> Mesh:
    """A round (or, with ``square`` above 2, squarish) section swept along a
    path. ``flat`` scales it across ``up``'s side."""
    p = np.asarray(path, float)
    n = len(p)
    rad = [float(radius)] * n if isinstance(radius, (int, float)) else [float(v) for v in radius]
    nxt = np.roll(p, -1, 0) - p
    seg = [nxt[i] / np.linalg.norm(nxt[i]) for i in range(n if closed else n - 1)]
    tang = []
    for i in range(n):
        if closed:
            t = seg[i - 1] + seg[i]
        else:
            t = seg[0] if i == 0 else seg[-1] if i == n - 1 else seg[i - 1] + seg[i]
        tang.append(t / np.linalg.norm(t))
    u0 = np.asarray(up, float) if up is not None else (np.array([0.0, 0.0, 1.0]) if abs(tang[0][2]) < 0.9 else np.array([0.0, 1.0, 0.0]))
    sections = []
    a = u0 - tang[0] * (u0 @ tang[0])
    a /= np.linalg.norm(a)
    for i in range(n):
        a = a - tang[i] * (a @ tang[i])
        a /= np.linalg.norm(a)
        b = np.cross(tang[i], a)
        # keep the section's width through a bend
        k = 1.0
        if closed or 0 < i < n - 1:
            k = 1.0 / max(0.5, float(tang[i] @ seg[i if i < len(seg) else 0]))
        s = []
        for j in range(segments):
            t = TAU * j / segments
            c, d = math.cos(t), math.sin(t)
            if square != 2.0:
                c = math.copysign(abs(c) ** (2.0 / square), c)
                d = math.copysign(abs(d) ** (2.0 / square), d)
            s.append(p[i] + rad[i] * (a * c * k + b * d * flat))
        sections.append([tuple(map(float, q)) for q in s])
    from architectworks.geom.mesh import loft

    m = loft(sections, closed=closed)
    # the grain runs along the sweep
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]) if closed else p, axis=0), axis=1))])
    uv = []
    for fi, f in enumerate(m.faces):
        if fi < (n if closed else n - 1) * segments:
            i, j = divmod(fi, segments)
            r = rad[i]
            at = {i * segments + j: (dist[i], j), i * segments + (j + 1) % segments: (dist[i], j + 1), ((i + 1) % n) * segments + (j + 1) % segments: (dist[i + 1], j + 1), ((i + 1) % n) * segments + j: (dist[i + 1], j)}
            uv.append([(float(at[v][0]), at[v][1] / segments * TAU * r) for v in f])
        else:
            uv.append([(m.verts[v][0], m.verts[v][1]) for v in f])
    m.uv = uv
    return m


def leg(a: Vec3, b: Vec3, r0: float, r1: float, segments: int = 20) -> Mesh:
    """A turned leg from ``a`` (top) to ``b`` (foot), swelling a little
    below the top."""
    pts = [tuple(a[k] + (b[k] - a[k]) * t for k in range(3)) for t in (0.0, 0.25, 0.97, 1.0)]
    return tube(pts, [r0, r0 * 0.55 + (r0 + (r1 - r0) * 0.25) * 0.5, r1, r1 * 0.8], segments)


def outline_rect(w: float, d: float, r: float, corner: int = 8, sides: int = 1) -> list[Vec2]:
    """A rounded rectangle, counter-clockwise."""
    r = min(r, w / 2, d / 2)
    out: list[Vec2] = []
    for cx, cy, a0 in ((w / 2 - r, d / 2 - r, 0.0), (-(w / 2 - r), d / 2 - r, 90.0), (-(w / 2 - r), -(d / 2 - r), 180.0), (w / 2 - r, -(d / 2 - r), 270.0)):
        for i in range(corner + 1):
            t = math.radians(a0 + 90.0 * i / corner)
            out.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    clean = [q for i, q in enumerate(out) if math.dist(q, out[i - 1]) > 1e-6]
    if sides <= 1:
        return clean
    full: list[Vec2] = []
    for i, q in enumerate(clean):
        p = clean[(i + 1) % len(clean)]
        long = math.dist(p, q) > 1.5 * r * math.radians(90.0 / corner) + 1e-6
        full.extend((q[0] + (p[0] - q[0]) * k / sides, q[1] + (p[1] - q[1]) * k / sides) for k in range(sides if long else 1))
    return full


def outline_polar(fn: Callable[[float], float], n: int = 72) -> list[Vec2]:
    return [(fn(TAU * i / n) * math.cos(TAU * i / n), fn(TAU * i / n) * math.sin(TAU * i / n)) for i in range(n)]


def outline_smooth(pts: Sequence[Vec2], per: int = 8, sharp: Sequence[int] = ()) -> list[Vec2]:
    """A closed Catmull-Rom curve through the points; corners stay at the
    points listed in ``sharp``."""
    n = len(pts)
    out: list[Vec2] = []
    for i in range(n):
        p1, p2 = np.array(pts[i]), np.array(pts[(i + 1) % n])
        p0 = 2 * p1 - p2 if i in sharp else np.array(pts[i - 1])
        p3 = 2 * p2 - p1 if (i + 1) % n in sharp else np.array(pts[(i + 2) % n])
        for k in range(per):
            t = k / per
            q = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - 3 * p2 + p3 - p0) * t**3)
            out.append((float(q[0]), float(q[1])))
    return out


def curve(pts: Sequence[Vec2], per: int = 6) -> list[Vec2]:
    """A smooth line through the points (an open Catmull-Rom curve)."""
    p = [np.asarray(q, float) for q in pts]
    p = [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    out: list[Vec2] = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        for k in range(per):
            t = k / per
            q = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - 3 * c + d - a) * t**3)
            out.append((float(q[0]), float(q[1])))
    return [*out, (float(p[-2][0]), float(p[-2][1]))]


def _inset(outline: Sequence[Vec2], by: float) -> list[Vec2]:
    """The outline moved in by ``by`` along its own normals (counter-
    clockwise outlines; a hole's outline moves into the solid with a
    negative number)."""
    n = len(outline)
    out = []
    for i, (x, y) in enumerate(outline):
        (x0, y0), (x1, y1) = outline[i - 1], outline[(i + 1) % n]
        ax, ay, bx, by_ = x - x0, y - y0, x1 - x, y1 - y
        la, lb = math.hypot(ax, ay) or 1e-9, math.hypot(bx, by_) or 1e-9
        nx, ny = -(ay / la + by_ / lb), ax / la + bx / lb  # left of travel: inward
        ln = math.hypot(nx, ny) or 1e-9
        out.append((x + nx / ln * by, y + ny / ln * by))
    return out


def _edge(r: float, steps: int = 3) -> list[tuple[float, float]]:
    """A quarter round: (how far in, how far down from the face)."""
    return [(r * (1 - math.sin(math.pi / 2 * i / steps)), r * (1 - math.cos(math.pi / 2 * i / steps))) for i in range(steps + 1)]


def pad(outline: Sequence[Vec2], z0: float, z1: float, r: float = 0.004, rings: int = 0, top: Callable[[float, float], float] | None = None, steps: int = 3, hole: Sequence[Vec2] | None = None) -> Mesh:
    """A board or cushion of any outline, its edges rounded to ``r``. With
    ``rings`` the faces are divided toward the middle, so that ``top`` (how
    far to raise the face at a plan point) can dish or crown them. With a
    ``hole`` (as many points as the outline, matched one to one) it is
    pierced, the hole's edges rounded too."""
    n = len(outline)
    if hole is not None and len(hole) != n:
        raise ValueError("a hole needs as many points as the outline")
    r = min(r, (z1 - z0) / 2 * 0.999)
    e = _edge(r, steps)
    outer = [(_inset(outline, i), z1 - d) for i, d in e] + [(_inset(outline, i), z0 + d) for i, d in reversed(e)]
    loops: list[tuple[list[Vec2], float]] = list(outer)  # from the top face, out, down, to the bottom face
    verts: list[Vec3] = []
    faces: list[tuple[int, ...]] = []

    def lift(x: float, y: float, z: float, upper: bool) -> float:
        return z + (top(x, y) if top is not None and upper else 0.0)

    def add_loop(pts: Sequence[Vec2], z: float, upper: bool) -> int:
        base = len(verts)
        verts.extend((x, y, lift(x, y, z, upper)) for x, y in pts)
        return base

    if hole is not None:
        inner = [(_inset(hole, -i), z0 + d) for i, d in e] + [(_inset(hole, -i), z1 - d) for i, d in reversed(e)]
        mids_top, mids_bot = [], []
        for k in range(1, rings + 1):
            t = k / (rings + 1)
            blend = lambda a, b: [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for p, q in zip(a, b)]  # noqa: E731
            mids_top.append((blend(inner[-1][0], outer[0][0]), z1))
            mids_bot.append((blend(outer[-1][0], inner[0][0]), z0))
        loops = [*outer, *mids_bot, *inner, *mids_top]
        zm = (z0 + z1) / 2
        bases = [add_loop(p, z, z > zm) for p, z in loops]
        for a, b in zip(bases, bases[1:] + bases[:1]):
            for j in range(n):
                k = (j + 1) % n
                faces.append((a + j, b + j, b + k, a + k))
        return Mesh(verts, faces, [0] * len(faces)).oriented_outward()

    zm = (z0 + z1) / 2
    bases = [add_loop(p, z, z > zm) for p, z in loops]
    for a, b in zip(bases, bases[1:]):
        for j in range(n):
            k = (j + 1) % n
            faces.append((a + j, b + j, b + k, a + k))
    if rings <= 0:
        faces.append(tuple(range(bases[0], bases[0] + n)))
        faces.append(tuple(reversed(range(bases[-1], bases[-1] + n))))
        return Mesh(verts, faces, [0] * len(faces)).oriented_outward()
    cx, cy = sum(p[0] for p in outline) / n, sum(p[1] for p in outline) / n
    for (pts, z), first, upper in ((loops[0], bases[0], True), (loops[-1], bases[-1], False)):
        prev = first
        for k in range(1, rings):
            t = 1.0 - k / rings
            b = add_loop([(cx + (x - cx) * t, cy + (y - cy) * t) for x, y in pts], z, upper)
            for j in range(n):
                q = (j + 1) % n
                faces.append((prev + j, prev + q, b + q, b + j) if upper else (prev + q, prev + j, b + j, b + q))
            prev = b
        c = len(verts)
        verts.append((cx, cy, lift(cx, cy, z, upper)))
        for j in range(n):
            q = (j + 1) % n
            faces.append((prev + j, prev + q, c) if upper else (prev + q, prev + j, c))
    return Mesh(verts, faces, [0] * len(faces)).oriented_outward()


def wrinkle(p: np.ndarray, amp: float, scale: float, seed: int) -> np.ndarray:
    """Slow, smooth unevenness over a set of points, about ``amp`` either
    way: the lie of cloth and stuffing."""
    rng = random.Random(seed)
    out = np.zeros(len(p))
    for _ in range(7):
        k = np.array([rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)]) / scale
        out += np.sin(p @ k * TAU / 2.2 + rng.uniform(0, TAU))
    return amp * out / 2.6


def cushion(w: float, d: float, h: float, crown: float = 0.02, r: float | None = None, channels: int = 0, seed: int = 0, div: tuple[int, int, int] = (12, 10, 2), sag: float = 0.003) -> Mesh:
    """An upholstered cushion lying flat: rounded edges, a crowned top,
    sides that bulge a little, and (``channels``) stitched channels running
    across its width."""
    r = r if r is not None else min(0.42 * h, 0.055)

    def deform(p: np.ndarray) -> np.ndarray:
        u, v, t = p[:, 0] / (w / 2), p[:, 1] / (d / 2), p[:, 2] / (h / 2)
        dome = np.clip((1 - np.abs(u) ** 3), 0, 1) * np.clip((1 - np.abs(v) ** 3), 0, 1)
        q = p.copy()
        q[:, 2] += np.sign(p[:, 2]) * dome * np.where(p[:, 2] > 0, crown, crown * 0.3) * np.abs(t) ** 2
        belly = 0.008 * (1 - np.clip(np.abs(t), 0, 1) ** 2)
        q[:, 0] += np.sign(u) * belly * np.abs(u) ** 6
        q[:, 1] += np.sign(v) * belly * np.abs(v) ** 6
        top_side = np.clip(t, 0, 1)
        q[:, 2] += wrinkle(p, sag, 0.28, seed) * top_side * dome
        if channels:
            y = (p[:, 1] / d + 0.5) * channels
            near = np.abs(y - np.round(y)) * d / channels
            inside = (np.round(y) > 0) & (np.round(y) < channels)
            q[:, 2] -= np.sign(p[:, 2]) * 0.011 * np.exp(-((near / 0.010) ** 2)) * inside * np.abs(t)
        return q

    return rbox(w, d, h, r, 4, div if not channels else (div[0], 10 * channels, div[2]), deform)


def pillow(w: float, d: float, t: float, seed: int = 0, n: int = 14) -> Mesh:
    """A soft pillow lying flat, its middle at z = 0: two faces meeting in a
    seam, the corners drawn out."""
    def spot(i: int, j: int) -> tuple[float, float, float]:
        u, v = -math.cos(math.pi * i / n), -math.cos(math.pi * j / n)
        pull_x = 1.0 - 0.055 * (1 - v * v)
        pull_y = 1.0 - 0.055 * (1 - u * u)
        thick = t / 2 * ((1 - u * u) * (1 - v * v)) ** 0.42
        return u * pull_x * w / 2, v * pull_y * d / 2, thick

    verts: list[Vec3] = []
    top = [[0] * (n + 1) for _ in range(n + 1)]
    bottom = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(n + 1):
            x, y, h = spot(i, j)
            top[i][j] = len(verts)
            rim = i in (0, n) or j in (0, n)
            e = 0.0 if rim else float(wrinkle(np.array([[x, y, 0.0]]), 0.05 * t, 0.16, seed)[0])
            verts.append((x, y, h + e))
            if rim:
                bottom[i][j] = top[i][j]
            else:
                bottom[i][j] = len(verts)
                verts.append((x, y, -h))
    faces = []
    for i in range(n):
        for j in range(n):
            quads = [(top[i][j], top[i + 1][j], top[i + 1][j + 1], top[i][j + 1]), (bottom[i][j], bottom[i][j + 1], bottom[i + 1][j + 1], bottom[i + 1][j])]
            if i in (0, n - 1) and j in (0, n - 1):
                # at a corner of the seam front and back share three points:
                # cut from the corner inwards, or both could cut off the same triangle
                k = 0 if (i == 0) == (j == 0) else 1
                quads = [t for q in quads for t in ((q[k], q[k + 1], q[k + 2]), (q[k], q[k + 2], q[(k + 3) % 4]))]
            faces.extend(quads)
    return Mesh(verts, faces, [0] * len(faces)).oriented_outward()


def drape(profile: Sequence[Vec2], length: float, t: float, folds: int = 9, seed: int = 0) -> Mesh:
    """Cloth lying over a bed: a line in x and z (across the bed and down its
    sides), ``length`` long in y, ``t`` thick, its edges a little uneven."""
    p = np.asarray(profile, float)
    d = np.gradient(p, axis=0)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    if nrm[len(nrm) // 2][1] < 0:
        nrm = -nrm
    rng = random.Random(seed)
    phases = [(rng.uniform(0, TAU), rng.uniform(0.6, 1.4)) for _ in range(3)]
    sections = []
    for i, (q, n_) in enumerate(zip(p, nrm)):
        s = i / (len(p) - 1)
        loop = []
        ys = [length * (k / folds - 0.5) for k in range(folds + 1)]
        ruck = [0.006 * sum(math.sin(3.1 * w * TAU * k / folds + ph + 2.2 * s) for ph, w in phases) for k in range(folds + 1)]
        skew = 0.02 * math.sin(3 * s + phases[0][0])
        for y, h in zip(ys, ruck):
            hh = max(0.0, h + 0.008)
            loop.append((float(q[0] + n_[0] * (t + hh)), y + skew, float(q[1] + n_[1] * (t + hh))))
        for y in reversed(ys):
            loop.append((float(q[0]), y + skew, float(q[1])))
        sections.append(loop)
    from architectworks.geom.mesh import loft, planar_faces

    return planar_faces(loft(sections))


# ---- pieces: sitting -----------------------------------------------------------------


def dining_chair(size: Sequence[float], **_) -> Mesh:
    """A light wooden chair: a dished seat on four splayed, turned legs, and
    a broad, rounded back, bowed round the sitter, with a hand-hold cut
    through the middle of it. Roles: wood."""
    w, d, h = size
    zs = 0.445
    parts = []
    # seat: wider at the front, softly squared
    def seat(t: float) -> float:
        c, s = abs(math.cos(t)), abs(math.sin(t))
        a, b = w / 2 * (1.0 + 0.045 * math.sin(t)), d / 2 * 0.94
        return 1.0 / ((c / a) ** 3.4 + (s / b) ** 3.4) ** (1 / 3.4)

    dish = lambda x, y: -0.010 * math.exp(-(((x / (0.30 * w)) ** 2 + ((y + 0.02) / (0.30 * d)) ** 2)))  # noqa: E731
    parts.append(grained(move(pad(outline_polar(seat, 64), 0.0, 0.026, 0.009, rings=6, top=dish), z=zs - 0.026), 1, _shift(1)))
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        parts.append(leg((sx * 0.33 * w, sy * 0.31 * d, zs - 0.015), (sx * 0.47 * w, sy * (0.46 if sy > 0 else 0.55) * d, 0.0), 0.0185, 0.0115))
    # back: a broad rounded shield, pierced, bowed and leaned
    bw, bh = w * 1.02, h - zs - 0.095

    def shield(t: float) -> Vec2:
        c, s = math.cos(t), math.sin(t)
        x = math.copysign(abs(c) ** (2 / 2.9), c) * bw / 2
        y = math.copysign(abs(s) ** (2 / 2.5), s) * bh / 2
        return x * (1.0 + 0.10 * (y / bh)), y + 0.018 * (1 - (2 * x / bw) ** 2)

    n = 64
    out = [shield(TAU * i / n) for i in range(n)]
    hole = [(0.062 * math.cos(TAU * i / n), 0.044 * math.sin(TAU * i / n) + 0.022) for i in range(n)]
    back = grained(pad(out, 0.0, 0.017, 0.006, rings=5, hole=hole), 0, _shift(2))
    bow, lean = 0.52, math.radians(13.0)
    z0 = h - bh / 2 - 0.018

    def stand(p: Vec3) -> Vec3:
        # the board's face (its z) toward the sitter, bowed about a post in front
        x, up, face = p
        th = x / bow
        rho = bow - face
        px, py = rho * math.sin(th), bow - rho * math.cos(th)
        y = -d / 2 * 0.90 + py
        zz = up
        return px, y - zz * math.sin(lean) - 0.035, z0 + zz * math.cos(lean)

    parts.append(back.transformed(stand).oriented_outward())
    # two stiles carry it, from under the seat
    for sx in (1, -1):
        foot = (sx * 0.23 * w, -0.33 * d, zs - 0.022)
        head_x, up = sx * 0.25 * w, 0.02
        a = stand((head_x, -bh / 2 + 0.01, 0.0))
        b = stand((head_x, up, -0.0005))
        pts = [foot, (foot[0] * 1.02, (foot[1] + a[1]) / 2 + 0.004, (foot[2] + a[2]) / 2), (a[0], a[1] - 0.006, a[2]), (b[0], b[1] - 0.004, b[2])]
        parts.append(tube(pts, [0.0125, 0.0125, 0.0115, 0.0075], 20))
    return merge(parts)


def lounge_chair(size: Sequence[float], **_) -> Mesh:
    """A low easy chair: two looped wooden sides joined by rails, with a
    channelled leather seat and back leaned between them. Roles: wood,
    leather."""
    w, d, h = size
    parts = []
    sx = w / 2 - 0.022
    zr = 0.29  # the seat's height under the cushion at the front
    side = [(0.0, 0.42 * d, 0.0), (0.0, 0.36 * d, zr), (0.0, 0.32 * d, 0.525), (0.0, 0.26 * d, 0.560), (0.0, 0.05 * d, 0.558), (0.0, -0.30 * d, 0.540), (0.0, -0.385 * d, 0.505), (0.0, -0.415 * d, 0.30), (0.0, -0.47 * d, 0.0)]
    # round the loop's corners off
    def smooth(pts: list[Vec3]) -> list[Vec3]:
        p = np.array(pts)
        for _ in range(3):
            q = [p[0]]
            for a, b in zip(p, p[1:]):
                q += [a * 0.75 + b * 0.25, a * 0.25 + b * 0.75]
            q.append(p[-1])
            p = np.array(q)
        return [tuple(map(float, v)) for v in p]

    loop = smooth(side)
    for s in (1, -1):
        rad = [0.017 + 0.004 * math.sin(math.pi * i / (len(loop) - 1)) for i in range(len(loop))]
        parts.append(move(tube(loop, rad, 20, flat=1.25, square=2.6, up=(0.0, 1.0, 0.0)), x=s * sx))

    def rail(z: float, front: bool, r: float) -> Mesh:
        # across from loop to loop, at the height z of its front or rear leg
        run = [p for p in loop if (p[1] > 0) == front]
        run.sort(key=lambda p: p[2])
        y = float(np.interp(z, [p[2] for p in run], [p[1] for p in run]))
        return tube([(-sx, y, z), (sx, y, z)], r, 20)

    under = [rail(zr - 0.035, True, 0.0165), rail(0.200, False, 0.0165)]
    behind = rail(0.485, False, 0.0145)
    parts += [*under, behind]
    sw = w - 0.11
    seat = turn(cushion(sw, 0.84 * d, 0.115, 0.018, channels=5, seed=3), 5.0, "x")  # its front edge up
    seat = _settle(move(seat, y=-0.02 * d, z=1.0), under, 2, 0.004)
    parts.append(role(seat, 1))
    # the back stands on the seat and leans on the rail behind it
    back = leaned(cushion(sw, h - 0.34, 0.095, 0.018, channels=5, seed=5), 20.0)
    parts.append(role(propped(move(back, z=1.0), [seat], [behind]), 1))
    return merge(parts)


def sofa(size: Sequence[float], seats: int = 3, bend: float = 0.0, **_) -> Mesh:
    """A low, armless sofa on a recessed wooden plinth: loose seat cushions,
    a padded back, back cushions and a few pillows; ``bend`` curves it
    round to follow a wall of that radius. Roles: cloth, wood, pillow,
    accent."""
    w, d, h = size
    seat_h = 0.40
    parts = []
    base = lambda ww, dd, hh, r, dv: rbox(ww, dd, hh, r, 3, dv)  # noqa: E731
    nx = max(1, round(w / 0.12)) if bend else 1
    parts.append(role(grained(move(base(w - 0.10, d - 0.16, 0.10, 0.006, (nx, 1, 1)), y=-0.02), 0), 1))
    parts.append(role(move(base(w, d, 0.145, 0.03, (nx, 2, 1)), z=0.10), 0))
    cw = w / seats
    back_t = 0.17
    seat, backs, loose = [], [], []
    for k in range(seats):
        x = -w / 2 + cw * (k + 0.5)
        seat.append(role(move(cushion(cw - 0.012, d - back_t - 0.02, seat_h - 0.235, 0.022, seed=11 + k, div=(12, 10, 2)), x, back_t / 2 + 0.012, 0.237), 0))
    frame = role(move(cushion(w, back_t, h - 0.24, 0.004, 0.06, seed=2, div=(max(10, nx), 3, 6)), y=-d / 2 + back_t / 2, z=0.238), 0)
    for k in range(seats):
        x = -w / 2 + cw * (k + 0.5)
        bc = leaned(cushion(cw - 0.03, h - seat_h + 0.03, 0.15, 0.03, seed=31 + k, div=(12, 8, 2)), 12.0)
        backs.append(role(propped(move(bc, x, z=1.0), seat, [frame]), 0))
    rng = random.Random(int(w * 100))
    where = [(-w / 2 + 0.30, 2, 0.46), (-w / 2 + 0.62, 3, 0.40), (w / 2 - 0.32, 2, 0.46)]
    for x, mat, s in where:
        # each leans on the cushions behind it, and on a pillow already there
        pl = leaned(pillow(s, s, 0.16, seed=int(s * 100) + mat), 24.0 + rng.uniform(-3, 3))
        pl = turn(pl, rng.uniform(-9, 9), "z")
        loose.append(role(propped(move(pl, x, z=1.0), seat, backs + loose, 0.012), mat))
    parts += [*seat, frame, *backs, *loose]
    m = merge(parts)
    return bent(m, bend, d) if bend else m


def bench(size: Sequence[float], bend: float = 0.0, **_) -> Mesh:
    """A slatted bench on slim blade legs, with a seat pad; ``bend`` curves
    it round a wall. Roles: wood, metal, cloth."""
    w, d, h = size
    parts = []
    n = 6
    nx = max(1, round(w / 0.12)) if bend else 1
    sw = d / n
    for k in range(n):
        parts.append(role(grained(move(rbox(w, sw - 0.010, 0.030, 0.004, 3, (nx, 1, 1)), y=-d / 2 + sw * (k + 0.5), z=h - 0.030), 0, _shift(40 + k)), 0))
    legs = max(2, round(w / 1.1) + 1)
    for k in range(legs):
        x = -w / 2 + 0.18 + (w - 0.36) * k / (legs - 1)
        for y in (-d / 2 + 0.03, d / 2 - 0.03):
            parts.append(role(move(rbox(0.045, 0.012, h - 0.042, 0.002, 3), x, y), 1))
        parts.append(role(move(rbox(0.045, d - 0.02, 0.012, 0.002, 3), x, 0.0, h - 0.042), 1))
    parts.append(role(move(cushion(w * 0.42, d - 0.03, 0.05, 0.006, seed=8, div=(max(8, nx), 6, 1)), -w * 0.18, 0.0, h), 2))
    m = merge(parts)
    return bent(m, bend, d) if bend else m


def stool(size: Sequence[float], **_) -> Mesh:
    """A round upholstered stool on a turned drum. Roles: wood, leather."""
    w, _d, h = size
    r = w / 2
    base = lathe([(0, 0), (r * 0.80, 0), (r * 0.82, 0.01), (r * 0.90, h - 0.10), (0, h - 0.10)], 48)
    t = 0.10
    prof = [(0.0, h - t)] + [(r - 0.045 + 0.045 * math.cos(a), h - t / 2 + (t / 2) * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 17)] + [(r * 0.5, h + 0.008), (0.0, h + 0.012)]
    return merge([role(grained(base, 2), 0), role(lathe(prof, 48), 1)])


# ---- pieces: tables ------------------------------------------------------------------


def dining_table(size: Sequence[float], **_) -> Mesh:
    """A long table: a thick, soft-cornered top, its underside eased away so
    that the edge looks thin, on four turned legs and a quiet apron.
    Roles: wood."""
    w, d, h = size
    t = 0.036
    top = outline_rect(w, d, 0.14, 10)
    parts = [grained(move(pad(top, 0.0, 0.018, 0.0085, steps=4), z=h - 0.018), 0, _shift(3))]
    under = pad(_inset(top, 0.022), 0.0, t - 0.018 + 0.002, 0.008, steps=4)
    parts.append(grained(move(under, z=h - t), 0, _shift(4)))
    ax, ay = w / 2 - 0.20, d / 2 - 0.14
    for s in (1, -1):
        parts.append(grained(move(rbox(2 * ax - 0.03, 0.022, 0.075, 0.003), 0.0, s * ay, h - t - 0.074), 0, _shift(5 + s)))
        parts.append(grained(move(rbox(0.022, 2 * ay - 0.03, 0.075, 0.003), s * ax, 0.0, h - t - 0.074), 1, _shift(8 + s)))
    for sx in (1, -1):
        for sy in (1, -1):
            parts.append(leg((sx * ax, sy * ay, h - t + 0.002), (sx * (ax + 0.075), sy * (ay + 0.05), 0.0), 0.030, 0.0165, 24))
    return merge(parts)


def _pebble(w: float, d: float, seed: int, lumps: float = 0.045) -> list[Vec2]:
    rng = random.Random(seed)
    ph = [rng.uniform(0, TAU) for _ in range(3)]

    def r(t: float) -> float:
        base = 1.0 / math.sqrt((math.cos(t) / (w / 2)) ** 2 + (math.sin(t) / (d / 2)) ** 2)
        return base * (1.0 + lumps * math.cos(2 * t + ph[0]) * 0.5 + lumps * math.cos(3 * t + ph[1]))

    return outline_polar(r, 96)


def coffee_table(size: Sequence[float], seed: int = 1, **_) -> Mesh:
    """A pebble-shaped low table on three stout turned legs. Roles: wood."""
    w, d, h = size
    parts = [grained(move(pad(_pebble(w, d, seed), 0.0, 0.034, 0.014, steps=5), z=h - 0.034), 0, _shift(12))]
    for a in (90.0, 215.0, 325.0):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        parts.append(leg((c * w * 0.27, s * d * 0.27, h - 0.030), (c * w * 0.33, s * d * 0.33, 0.0), 0.030, 0.020, 24))
    return merge(parts)


def side_table(size: Sequence[float], **_) -> Mesh:
    """A small round table: a tray top on one waisted, turned stem.
    Roles: wood."""
    w, _d, h = size
    r = w / 2
    stem = curve([(r * 0.56, 0.016), (r * 0.28, 0.034), (0.034, 0.10), (0.024, h * 0.52), (0.034, h - 0.11), (r * 0.30, h - 0.046), (r * 0.90, h - 0.026)], 7)
    prof = [(0, 0), (r * 0.56, 0), (r * 0.58, 0.006), (r * 0.575, 0.012), *stem, (r, h - 0.020), (r, h - 0.002), (r - 0.003, h), (r - 0.010, h), (r - 0.014, h - 0.008), (0, h - 0.008)]
    return grained(lathe(prof, 56), 2)


def nightstand(size: Sequence[float], **_) -> Mesh:
    """A bedside cabinet with rounded corners, one drawer and an open shelf,
    on short legs. Roles: wood, metal."""
    w, d, h = size
    parts = [
        grained(move(pad(outline_rect(w, d, 0.05, 8), 0.0, 0.022, 0.006), z=h - 0.022), 0, _shift(20)),
        grained(move(pad(outline_rect(w - 0.012, d - 0.012, 0.045, 8), 0.0, 0.018, 0.004), z=0.13), 0, _shift(21)),
        grained(move(rbox(w - 0.03, d - 0.03, 0.140, 0.006), z=h - 0.022 - 0.140), 0, _shift(22)),
    ]
    for s in (1, -1):
        parts.append(grained(move(rbox(0.018, d - 0.05, h - 0.30, 0.003), s * (w / 2 - 0.03), 0.0, 0.147), 2, _shift(23 + s)))
        for sy in (1, -1):
            parts.append(leg((s * (w / 2 - 0.06), sy * (d / 2 - 0.06), 0.135), (s * (w / 2 - 0.045), sy * (d / 2 - 0.045), 0.0), 0.014, 0.010))
    parts.append(grained(move(rbox(w - 0.045, 0.014, 0.118, 0.003), 0.0, d / 2 - 0.012, h - 0.022 - 0.129), 0, _shift(26)))
    knob = turn(lathe([(0, 0), (0.007, 0), (0.007, 0.010), (0.013, 0.014), (0.013, 0.020), (0.010, 0.023), (0, 0.023)], 24), -90.0, "x")
    parts.append(role(move(knob, 0.0, d / 2 - 0.006, h - 0.092), 1))
    return merge(parts)


def desk(size: Sequence[float], **_) -> Mesh:
    """A writing desk: a soft-cornered top on two splayed trestles, with a
    slim pair of drawers under it. Roles: wood, metal."""
    w, d, h = size
    parts = [grained(move(pad(outline_rect(w, d, 0.09, 10), 0.0, 0.030, 0.012, steps=4), z=h - 0.030), 0, _shift(30))]
    for s in (1, -1):
        x = s * (w / 2 - 0.20)
        parts.append(grained(move(rbox(0.05, d - 0.16, 0.045, 0.010), x, 0.0, h - 0.075), 1, _shift(31 + s)))
        for sy in (1, -1):
            parts.append(leg((x, sy * (d / 2 - 0.15), h - 0.05), (x + s * 0.05, sy * (d / 2 - 0.04), 0.0), 0.023, 0.014, 24))
        parts.append(tube([(x + s * 0.026, -(d / 2 - 0.10), h * 0.40), (x + s * 0.026, d / 2 - 0.10, h * 0.40)], 0.010, 20))
    dw = w - 0.62
    parts.append(grained(move(rbox(dw, d - 0.24, 0.085, 0.006), 0.0, -0.02, h - 0.030 - 0.085), 0, _shift(35)))
    knob = turn(lathe([(0, 0), (0.006, 0), (0.006, 0.010), (0.012, 0.014), (0.012, 0.020), (0, 0.022)], 24), -90.0, "x")
    for s in (1, -1):
        parts.append(grained(move(rbox(dw / 2 - 0.008, 0.012, 0.070, 0.003), s * dw / 4, d / 2 - 0.138, h - 0.030 - 0.079), 0, _shift(36 + s)))
        parts.append(role(move(knob, s * dw / 4, d / 2 - 0.134, h - 0.074), 1))
    return merge(parts)


# ---- pieces: beds, rugs, cloth ---------------------------------------------------------


def bed(size: Sequence[float], seed: int = 0, **_) -> Mesh:
    """A platform bed, its head at the back (-Y): a wooden deck on a
    recessed plinth, a low bowed headboard, linen, pillows and a throw
    across the foot. ``size`` is the mattress, and the headboard's height.
    Roles: wood, sheet, cover, throw, accent."""
    w, l, h = size
    parts = []
    deck_z, deck_t = 0.16, 0.07
    parts.append(grained(move(rbox(w - 0.36, l - 0.40, deck_z + 0.004, 0.006), z=0.0), 0, _shift(50)))
    parts.append(grained(move(pad(outline_rect(w + 0.18, l + 0.12, 0.10, 8), 0.0, deck_t, 0.018, steps=4), z=deck_z), 1, _shift(51)))
    # headboard: a bowed board with a rounded top, leaning back a little
    hw, hh = w + 0.62, h - deck_z
    board = grained(pad(outline_rect(hw, hh, 0.16, 10, sides=18), 0.0, 0.030, 0.012, steps=4, rings=4), 0, _shift(52))
    bow = 2.6

    def stand(p: Vec3) -> Vec3:
        x, up, face = p
        rho = bow - face
        return rho * math.sin(x / bow), -l / 2 - 0.115 + bow - rho * math.cos(x / bow) - 0.10 * (up + hh / 2) / hh, deck_z + hh / 2 + up

    head = board.transformed(stand).oriented_outward()
    parts.append(head)
    zm = deck_z + deck_t
    parts.append(role(move(rbox(w, l, 0.24, 0.07, 4, (6, 8, 1)), z=zm), 1))
    linen = [parts[-1]]
    zt = zm + 0.24
    # the cover: over the mattress from below the pillows to the foot, and
    # down the sides, with the slackness of linen
    cl = l * 0.70
    y0 = l / 2 - cl / 2 + 0.03

    def slack(p: np.ndarray) -> np.ndarray:
        q = p.copy()
        up = np.clip(p[:, 2] / 0.12, -1, 1)
        q[:, 2] += (wrinkle(p, 0.010, 0.34, 70 + seed) + wrinkle(p, 0.0045, 0.12, 71 + seed)) * (up > 0)
        out = wrinkle(p, 0.010, 0.20, 72 + seed) * np.clip(1 - up, 0, 1)
        q[:, 0] += np.sign(p[:, 0]) * np.abs(p[:, 0] / (w / 2)) ** 8 * (out + 0.012 * np.clip(-up, 0, 1))
        q[:, 1] += np.where(p[:, 1] > 0, np.abs(p[:, 1] / (cl / 2)) ** 8 * out, 0.0)
        return q

    parts.append(role(move(rbox(w + 0.075, cl, 0.245, 0.055, 4, (30, 28, 3), slack), 0.0, y0, zt - 0.205), 2))
    # the turned-back fold of the sheet
    linen.append(parts[-1])
    fold = lambda p: np.column_stack([p[:, 0], p[:, 1], p[:, 2] + wrinkle(p, 0.006, 0.18, 73 + seed)])  # noqa: E731
    parts.append(role(move(rbox(w + 0.085, 0.24, 0.235, 0.05, 4, (24, 5, 2), fold), 0.0, y0 - cl / 2 + 0.08, zt - 0.182), 1))
    linen.append(parts[-1])
    # pillows: a pair propped on the headboard, a pair on those, and a small
    # one in front, each standing on the bed and leaning on what is behind it
    n = 2 if w > 1.3 else 1
    pw = min(0.70, w / n - 0.04)
    first, second = [], []
    for k in range(n):
        x = (k - (n - 1) / 2) * (w / n)
        a = move(leaned(pillow(pw, 0.46, 0.19, seed=80 + k), 22.0), x, z=2.0)
        first.append(role(propped(a, linen, [head], 0.012), 1))
    for k in range(n):
        x = (k - (n - 1) / 2) * (w / n)
        b = move(turn(leaned(pillow(pw * 0.94, 0.44, 0.18, seed=84 + k), 32.0), 3.0 - 6.0 * k, "z"), x, z=2.0)
        second.append(role(propped(b, linen, first, 0.012), 2))
    c = move(leaned(pillow(0.52, 0.32, 0.14, seed=88), 38.0), z=2.0)
    parts += [*first, *second, role(propped(c, linen, second, 0.012), 4)]
    # the throw, over the foot and down both sides
    half = w / 2 + 0.058
    top = zt + 0.052
    line = [(-half - 0.012, top - 0.30), (-half - 0.010, top - 0.14), (-half - 0.004, top - 0.05), (-half + 0.022, top - 0.012), (-half + 0.07, top + 0.002)]
    line += [(x, top + 0.004) for x in np.linspace(-half + 0.16, half - 0.16, 14)]
    line += [(-x, z) for x, z in reversed(line[:5])]
    parts.append(role(move(drape(line, 0.52, 0.012, seed=9 + seed), y=l / 2 - 0.50), 3))
    return merge(parts)


def rug(size: Sequence[float], shape: str = "rect", bend: float = 0.0, seed: int = 4, **_) -> Mesh:
    """A thick wool rug: ``rect`` with rounded corners, ``round``,
    ``pebble``, or (with ``bend``) a crescent that follows a curved wall.
    Roles: pile."""
    w, d, h = size
    if bend:
        n = max(8, round(w / 0.10))
        out = outline_rect(w, d, d * 0.42, 10, sides=n)
        return bent(pad(out, 0.0, h, h * 0.45, steps=3, rings=5), bend, d)
    if shape == "round":
        out = outline_polar(lambda t: w / 2, 96)
    elif shape == "pebble":
        out = _pebble(w, d, seed, 0.05)
    else:
        out = outline_rect(w, d, 0.05, 6)
    return pad(out, 0.0, h, h * 0.45, steps=3)


# ---- pieces: lamps -----------------------------------------------------------------------


def _shell(r0: float, r1: float, z0: float, z1: float, t: float, sag: float, n: int = 10) -> list[Vec2]:
    """The closed section of a thin turned disc from radius r0 (at z0) out to
    r1 (at z1), curving, its rim rounded."""
    mid = [(r0 + (r1 - r0) * i / n, z0 + (z1 - z0) * (i / n) ** 1.6 + sag * math.sin(math.pi * i / n)) for i in range(n + 1)]
    under = [(r, z - t / 2) for r, z in mid]
    over = [(r, z + t / 2) for r, z in mid]
    tip = [(r1 + t * 0.45, z1 - t * 0.2), (r1 + t * 0.45, z1 + t * 0.2)]
    return under + tip + list(reversed(over))


def pendant(size: Sequence[float], drop: float = 0.6, bar: float = 0.0, **_) -> Mesh:
    """A layered pendant lamp: four thin white discs of different widths,
    hung one under another round a glowing globe, on a cord. The origin is
    the bottom of the lamp. ``drop`` is the length of cord above it, and
    ``bar`` the length of a rod it hangs from (across a skylight's ring).
    Roles: shade, glow, metal."""
    w, _d, h = size
    r = w / 2
    parts = []
    #          outer radius, height of rim, height at the stem, inner radius
    for ro, zr, zi, ri in ((0.60 * r, 0.02 * h, 0.13 * h, 0.17 * r), (1.00 * r, 0.27 * h, 0.40 * h, 0.17 * r), (0.80 * r, 0.52 * h, 0.64 * h, 0.13 * r), (0.46 * r, 0.76 * h, 0.86 * h, 0.05 * r)):
        parts.append(role(lathe(_shell(ri, ro, zi, zr, 0.0035, 0.018 * h), 96), 0))
    rb = 0.135 * r + 0.018
    globe = [(0.0, 0.14 * h - rb)] + [(rb * math.cos(a), 0.14 * h + rb * 1.25 + rb * math.sin(a) * 1.0 - rb * 0.25) for a in np.linspace(-math.pi / 2, math.pi / 2, 17)[1:-1]] + [(0.0, 0.14 * h + 2 * rb)]
    parts.append(role(lathe(globe, 32), 1))
    parts.append(role(lathe([(0, 0.14 * h + 1.7 * rb), (0.012, 0.14 * h + 1.7 * rb), (0.012, 0.94 * h), (0.030, 0.96 * h), (0.030, 0.985 * h), (0.005, h + 0.03), (0, h + 0.03)], 24), 2))
    for k in range(3):  # three fine rods tie the discs together
        c, s = math.cos(TAU * k / 3 + 0.5), math.sin(TAU * k / 3 + 0.5)
        parts.append(role(tube([(0.25 * r * c, 0.25 * r * s, 0.10 * h), (0.20 * r * c, 0.20 * r * s, 0.84 * h)], 0.0022, 20), 2))
    parts.append(role(tube([(0, 0, h), (0, 0, h + drop)], 0.0028, 20), 2))
    if bar:
        parts.append(role(tube([(-bar / 2, 0, h + drop), (bar / 2, 0, h + drop)], 0.0095, 20), 2))
    else:
        parts.append(role(lathe([(0, h + drop - 0.022), (0.052, h + drop - 0.020), (0.056, h + drop - 0.014), (0.056, h + drop), (0, h + drop)], 32), 2))
    return merge(parts)


def paper_lantern(size: Sequence[float], **_) -> Mesh:
    """A tall floor lamp: a ribbed paper lantern on three thin legs.
    Roles: paper, metal."""
    w, _d, h = size
    r = w / 2
    body = h - 0.36
    ribs = 26
    prof: list[Vec2] = [(0.0, 0.36), (r * 0.34, 0.36)]
    for i in range(ribs * 3 + 1):
        t = i / (ribs * 3)
        swell = (max(0.0, 1.0 - (2 * t - 1) ** 2)) ** 0.42
        rr = r * (0.34 + 0.66 * swell) - 0.0045 * abs(math.sin(math.pi * t * ribs))
        prof.append((rr, 0.363 + (body - 0.006) * t))
    prof += [(r * 0.34, h), (0.0, h)]
    parts = [role(lathe(prof, 48), 0)]
    parts.append(role(lathe([(r * 0.345, 0.350), (r * 0.375, 0.350), (r * 0.375, 0.366), (r * 0.345, 0.366)], 48), 1))
    for k in range(3):
        c, s = math.cos(TAU * k / 3 + 0.3), math.sin(TAU * k / 3 + 0.3)
        parts.append(role(tube([(r * 0.36 * c, r * 0.36 * s, 0.37), (r * 0.72 * c, r * 0.72 * s, 0.0)], 0.0055, 20), 1))
    return merge(parts)


def table_lamp(size: Sequence[float], **_) -> Mesh:
    """A small mushroom lamp: a domed shade over a turned foot, the light
    showing under the rim. Roles: shade, wood, glow."""
    w, _d, h = size
    r = w / 2
    dome_z = h * 0.56
    out = [(r * math.cos(a), dome_z + (h - dome_z) * math.sin(a)) for a in np.linspace(0, math.pi / 2, 12)[:-1]]
    inn = [((r - 0.004) * math.cos(a), dome_z + (h - dome_z - 0.004) * math.sin(a)) for a in np.linspace(math.pi / 2, 0, 12)[1:]]
    shade = lathe([(0, h)] + [(q[0], q[1]) for q in reversed(out)] + [(q[0], q[1] + 0.0005) for q in reversed(inn)] + [(0, h - 0.004)], 48)
    foot = lathe([(0, 0), (r * 0.52, 0), (r * 0.54, 0.006), (r * 0.50, 0.016), (r * 0.16, 0.045), (r * 0.12, h * 0.30), (r * 0.17, dome_z), (0, dome_z)], 40)
    bulb_r = r * 0.34
    bulb = [(0.0, dome_z - 0.002)] + [(bulb_r * math.cos(a), dome_z + 0.012 + bulb_r * 0.8 + bulb_r * 0.8 * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 11)[1:-1]] + [(0.0, dome_z + 0.012 + bulb_r * 1.6)]
    return merge([role(shade.oriented_outward(), 0), role(grained(foot, 2), 1), role(lathe(bulb, 28), 2)])


# ---- pieces: storage and books --------------------------------------------------------------


def _book(w: float, d: float, h: float, cover: int, pages: int) -> Mesh:
    """A closed book standing on its foot, spine toward +Y."""
    t = 0.003
    from architectworks.geom.mesh import box

    parts = [
        box(-w / 2, -w / 2 + t, -d / 2, d / 2, 0.0, h),
        box(w / 2 - t, w / 2, -d / 2, d / 2, 0.0, h),
        box(-w / 2 + t, w / 2 - t, d / 2 - t, d / 2, 0.0, h),
        role(box(-w / 2 + t, w / 2 - t, -d / 2 + 0.004, d / 2 - t, 0.003, h - 0.003), pages),
    ]
    for p in parts[:3]:
        role(p, cover)
    return merge(parts)


def bookcase(size: Sequence[float], bend: float = 0.0, seed: int = 7, **_) -> Mesh:
    """A long, low bookcase of two shelves and upright partitions, filled
    but not crammed; ``bend`` curves it round a wall. Roles: wood, paper,
    book_a, book_b, book_c."""
    w, d, h = size
    t = 0.024
    nx = max(2, round(w / 0.10)) if bend else 1
    kick = 0.07
    parts = [
        grained(move(rbox(w, d, t + 0.006, 0.006, 3, (nx, 1, 1)), z=h - t - 0.006), 0, _shift(60)),
        grained(move(rbox(w - 0.002, d - 0.012, t, 0.003, 3, (nx, 1, 1)), y=-0.006, z=kick), 0, _shift(61)),
        grained(move(rbox(w - 0.06, d - 0.06, kick, 0.003, 3, (nx, 1, 1)), y=-0.02), 0, _shift(62)),
        grained(move(rbox(w - 0.004, 0.010, h - kick - 0.03, 0.002, 3, (nx, 1, 1)), y=-d / 2 + 0.008, z=kick + 0.004), 0, _shift(63)),
    ]
    mid = kick + t + (h - kick - 2 * t) * 0.52
    parts.append(grained(move(rbox(w - 0.004, d - 0.022, t * 0.8, 0.003, 3, (nx, 1, 1)), y=-0.006, z=mid), 0, _shift(64)))
    bays = max(2, round(w / 0.62))
    bw = w / bays
    for k in range(bays + 1):
        x = -w / 2 + bw * k + (t / 2 if k == 0 else -t / 2 if k == bays else 0.0)
        parts.append(grained(move(rbox(t, d - 0.014, h - kick - t + 0.002, 0.003), x, -0.005, kick), 2, _shift(65 + k)))
    wood = merge(parts)
    rng = random.Random(seed)
    books = []
    for k in range(bays):
        for z, room in ((kick + t, mid - kick - t), (mid + t * 0.8, h - t - 0.006 - mid - t * 0.8)):
            x = -w / 2 + bw * k + t + 0.006
            end = x + (bw - t - 0.02) * rng.choice((0.45, 0.62, 0.8, 0.93))
            if rng.random() < 0.12:
                continue
            while x < end:
                bt = rng.uniform(0.014, 0.042)
                if x + bt > end:
                    break
                bh = min(room - 0.015, rng.uniform(0.62, 0.95) * room)
                bd = rng.uniform(0.15, min(0.22, d - 0.05))
                books.append((move(_book(bt - 0.0008, bd, bh, rng.choices((1, 2, 3, 4), (3, 2, 2, 2))[0], 1), 0.0, 0.0, z), x + bt / 2, d / 2 - 0.045 - bd / 2))
                x += bt
    mid_r = bend - d / 2 if bend else 0.0
    placed = []
    for m, x, y in books:
        if bend:
            th = x / mid_r
            rho = bend - (y + d / 2)
            m = turn(m, math.degrees(th))
            placed.append(move(m, rho * math.cos(-math.pi / 2 + th), rho * math.sin(-math.pi / 2 + th)))
        else:
            placed.append(move(m, x, y))
    return merge([bent(wood, bend, d) if bend else wood, *placed])


def book_stack(size: Sequence[float], seed: int = 1, **_) -> Mesh:
    """A few books lying one on another, not quite square. Roles: book_a,
    book_b, book_c, paper."""
    w, d, h = size
    rng = random.Random(seed)
    parts, z = [], 0.0
    k = 0
    while z < h - 0.012:
        t = min(h - z, rng.uniform(0.018, 0.036))
        b = _book(t, d * rng.uniform(0.86, 1.0) * (1 - 0.06 * k), w * rng.uniform(0.88, 1.0) * (1 - 0.06 * k), k % 3, 3)
        # lay it down: its thickness becomes the height, its foot to the left
        b = b.transformed(lambda p, z=z, t=t, m=max(p[2] for p in b.verts): (p[2] - m / 2, p[1], z + t / 2 - p[0]))
        parts.append(turn(b.oriented_outward(), rng.uniform(-9, 9)))
        z += t
        k += 1
    return merge(parts)


# ---- pieces: pots, bowls, wood ------------------------------------------------------------------


def _pot_outer(r: float, h: float, belly: float) -> list[Vec2]:
    """The outside of a round-bellied pot, from the foot to the rim."""
    pts = []
    for i in range(15):
        t = i / 14
        pts.append((r * (belly + (1 - belly) * math.sin(math.pi * (0.10 + 0.74 * t))), h * t))
    return pts


def pot(size: Sequence[float], belly: float = 0.30, **_) -> Mesh:
    """A round-bellied clay pot filled with earth to just under its lip.
    Roles: clay, earth."""
    w, _d, h = size
    out = _pot_outer(w / 2, h, belly)
    rim = out[-1][0]
    wall = max(0.008, 0.035 * w)
    prof = [(0.0, 0.0), (out[0][0] - 0.004, 0.0), *out[1:], (rim - wall * 0.15, h + wall * 0.35), (rim - wall * 0.75, h + wall * 0.35), (rim - wall, h - 0.002), (rim - wall, h * 0.84), (0.0, h * 0.84)]
    clay = lathe(prof, 56)
    level = h * 0.90
    earth = lathe([(0.0, h * 0.845), (rim - wall - 0.002, h * 0.845), (rim - wall - 0.002, level - 0.006), ((rim - wall) * 0.6, level + 0.006), (0.0, level + 0.012)], 40, 0.0)
    return merge([role(clay, 0), role(earth, 1)])


def bowl(size: Sequence[float], **_) -> Mesh:
    """A wide, shallow turned bowl. Roles: clay."""
    w, _d, h = size
    r = w / 2
    t = 0.006
    out = [(r * (0.30 + 0.70 * math.sin(math.pi / 2 * i / 12)), h * (1 - math.cos(math.pi / 2 * i / 12)) ** 0.9 * 0.98 + 0.004) for i in range(13)]
    inn = [(q[0] - t, q[1] + t * 0.8) for q in reversed(out[:-1])]
    return lathe([(0, 0), (r * 0.28, 0), *out, (r - t * 0.5, out[-1][1] + 0.002), (r - t, out[-1][1] - 0.002), *inn, (0, out[0][1] + t * 0.8)], 64)


def fruit(size: Sequence[float], seed: int = 2, **_) -> Mesh:
    """Oranges, to fill a bowl. Roles: fruit."""
    w, _d, h = size
    rng = random.Random(seed)
    from architectworks.geom.mesh import sphere

    r = h * 0.42
    parts = []
    for k in range(6):
        a = TAU * k / 6 + rng.uniform(-0.1, 0.1)
        rr = r * rng.uniform(0.92, 1.04)
        parts.append(move(stretch(sphere(rr, 24, 14), 1.0, 1.0, 0.93), (w / 2 - r) * math.cos(a) * 0.86, (w / 2 - r) * math.sin(a) * 0.86, rr))
    for k in range(2):
        parts.append(move(sphere(r * 0.97, 24, 14), (k - 0.5) * r * 1.9, 0.0, r * 2.0))
    return merge(parts)


def vase(size: Sequence[float], **_) -> Mesh:
    """A tall bottle vase. Roles: clay."""
    w, _d, h = size
    r = w / 2
    prof = [(0, 0), (r * 0.62, 0), (r * 0.70, 0.004), (r * 0.94, h * 0.16), (r, h * 0.30), (r * 0.90, h * 0.46), (r * 0.52, h * 0.62), (r * 0.27, h * 0.74), (r * 0.22, h * 0.86), (r * 0.27, h * 0.98), (r * 0.27, h), (r * 0.22, h), (r * 0.17, h * 0.86), (0, h * 0.84)]
    pts = np.array(prof)
    fine = [tuple(pts[0])]
    for i in range(len(pts) - 1):  # smooth the shoulder
        p0, p1, p2, p3 = pts[max(0, i - 1)], pts[i], pts[i + 1], pts[min(len(pts) - 1, i + 2)]
        steps = 5 if 2 <= i <= 8 else 1
        for k in range(1, steps + 1):
            t = k / steps
            q = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - 3 * p2 + p3 - p0) * t**3) if steps > 1 else p2
            fine.append((max(0.0, float(q[0])), float(q[1])))
    return lathe(fine, 48)


def log_basket(size: Sequence[float], seed: int = 3, **_) -> Mesh:
    """Split firewood stacked in an open steel hoop. Roles: metal, log."""
    w, d, h = size
    r = w / 2
    parts = []
    hoop = [((r - 0.007) * math.cos(TAU * i / 48), 0.0, r + (r - 0.007) * math.sin(TAU * i / 48)) for i in range(48)]
    for y in (-d / 2 + 0.03, d / 2 - 0.03):
        parts.append(role(move(tube(hoop, 0.007, 20, closed=True), y=y), 0))
    for x, z in ((-0.5 * r, 0.134 * r), (0.5 * r, 0.134 * r)):
        parts.append(role(tube([(x, -d / 2 + 0.03, z), (x, d / 2 - 0.03, z)], 0.006, 20), 0))
    rng = random.Random(seed)
    lr = 0.047
    row = 0
    z = 0.030 + lr
    while z < 2 * r * 0.70:
        half = math.sqrt(max(0.0, (r - 0.012) ** 2 - (z - r) ** 2)) - lr
        n = int(2 * half / (2 * lr * 1.02))
        for k in range(n + 1):
            x = (k - n / 2) * 2 * lr * 1.02
            if abs(x) > half + 1e-6:
                continue
            rr = lr * rng.uniform(0.86, 0.99)
            m = lathe([(0, 0), (rr * 0.98, 0), (rr, 0.004), (rr * 0.99, d * 0.9 - 0.004), (rr * 0.97, d * 0.9), (0, d * 0.9)], 20, 0.03, seed + 31 * row + k)
            parts.append(role(move(turn(grained(m, 2, _shift(90 + k)), -90.0, "x"), x + rng.uniform(-0.002, 0.002), -d * 0.45 + rng.uniform(-0.015, 0.015), z), 1))
        z += lr * 1.76
        row += 1
    return merge(parts)


def screen(size: Sequence[float], **_) -> Mesh:
    """A low wall of upright boards, both sides, under a rounded cap rail.
    Roles: wood."""
    w, d, h = size
    n = max(1, round(w / 0.092))
    bw = w / n
    parts = []
    for k in range(n):
        parts.append(grained(move(rbox(bw - 0.0015, d - 0.030, h - 0.040, 0.0035), -w / 2 + bw * (k + 0.5), 0.0, 0.0), 2, _shift(110 + k)))
    parts.append(grained(move(rbox(w + 0.02, d, 0.044, 0.012, 4), z=h - 0.044), 0, _shift(140)))
    return merge(parts)


def log_post(size: Sequence[float], seed: int = 5, **_) -> Mesh:
    """A peeled log standing as a post: not quite round, not quite
    straight, its butt a little thicker. Roles: wood."""
    w, _d, h = size
    r = w / 2
    rng = random.Random(seed)
    ph = [rng.uniform(0, TAU) for _ in range(6)]
    n, seg = 18, 40
    sections = []
    for i in range(n + 1):
        z = h * i / n
        t = z / max(h, 1e-9)
        cx = 0.006 * math.sin(2.1 * t * math.pi + ph[0]) * math.sin(math.pi * t)
        cy = 0.006 * math.sin(1.7 * t * math.pi + ph[1]) * math.sin(math.pi * t)
        s = []
        for j in range(seg):
            a = TAU * j / seg
            q = 1.0 - 0.07 * t + 0.018 * math.cos(2 * a + ph[2] + 1.2 * t) + 0.012 * math.cos(3 * a + ph[3] - 2.0 * t) + 0.007 * math.cos(5 * a + ph[4] + 4.0 * t) + 0.006 * math.sin(9 * t + ph[5] + a)
            s.append((cx + r * q * math.cos(a), cy + r * q * math.sin(a), z))
        sections.append(s)
    from architectworks.geom.mesh import loft, planar_faces

    m = loft(sections)
    uv = []
    for fi, f in enumerate(m.faces):
        if fi < n * seg:
            i, j = divmod(fi, seg)
            at = {i * seg + j: (i, j), i * seg + (j + 1) % seg: (i, j + 1), (i + 1) * seg + (j + 1) % seg: (i + 1, j + 1), (i + 1) * seg + j: (i + 1, j)}
            uv.append([(h * at[v][0] / n, TAU * r * at[v][1] / seg) for v in f])
        else:
            uv.append([(m.verts[v][0], m.verts[v][1]) for v in f])
    m.uv = uv
    return m if h > 0 else planar_faces(m)


# ---- pieces: music ----------------------------------------------------------------------------------


def grand_piano(size: Sequence[float], lid: float = 34.0, **_) -> Mesh:
    """A baby grand, keys at the front (+Y), the lid propped open away from
    its straight side. Roles: lacquer, ivory, ebony, brass."""
    from architectworks.geom.mesh import box

    w, d, h = size
    a, f = w / 2, d / 2
    z0, zt = h - 0.30, h  # the case
    # seen from above, player at +Y facing -Y: bass on the player's left, +X
    ctrl = [(-a, f), (-a, f - 0.42), (-a + 0.02, f - 0.62), (-a * 0.62, f - 0.86), (-a * 0.10, f - 1.10), (a * 0.22, -f + 0.10), (a * 0.58, -f), (a * 0.90, -f + 0.10), (a, -f + 0.36), (a, f)]
    outline = outline_smooth(ctrl, 8, sharp=(0, 1, 8, 9))
    area = sum(outline[i][0] * outline[(i + 1) % len(outline)][1] - outline[(i + 1) % len(outline)][0] * outline[i][1] for i in range(len(outline)))
    if area < 0:
        outline = outline[::-1]
    parts = []
    # the rim, a ring; the iron plate lies inside it
    inner = _inset(outline, 0.038)
    parts.append(role(pad(outline, z0, zt, 0.004, hole=inner), 0))
    plate = _inset(outline, 0.0385)
    parts.append(role(pad(plate, zt - 0.12, zt - 0.105, 0.002), 3))
    parts.append(role(pad(plate, z0 + 0.002, z0 + 0.030, 0.002), 0))
    # strings, a few dozen of them, fanning from the front to the tail
    rng = np.linspace(-a + 0.12, a - 0.10, 34)
    from shapely.geometry import LineString, Polygon

    room = Polygon(outline).buffer(-0.075)  # not _inset: that far in, its line crosses itself
    for x in rng:
        seg_ = LineString([(x, f - 0.36), (x + 0.05, -f)]).intersection(room)
        if seg_.is_empty or seg_.length < 0.12:
            continue
        geom = max(getattr(seg_, "geoms", [seg_]), key=lambda s: s.length)
        (x0, y0), (x1, y1) = geom.coords[0], geom.coords[-1]
        parts.append(role(tube([(x0, y0, zt - 0.085), (x1, y1, zt - 0.085)], 0.0011, 6), 3))
    # key bed, cheeks, fallboard and keys
    parts.append(role(move(rbox(w - 0.004, 0.30, 0.075, 0.004), 0.0, f + 0.022, z0 + 0.02), 0))
    for s in (1, -1):
        parts.append(role(move(rbox(0.085, 0.29, 0.115, 0.012), s * (a - 0.045), f + 0.020, z0 + 0.085), 0))
    parts.append(role(move(turn(rbox(w - 0.17, 0.020, 0.125, 0.004), 12.0, "x"), 0.0, f - 0.098, z0 + 0.098), 0))
    kw = (w - 0.172) / 52
    yk0, yk1 = f - 0.080, f + 0.070
    for i in range(52):
        x = -(w - 0.172) / 2 + kw * (i + 0.5)
        parts.append(role(box(x - kw / 2 + 0.0005, x + kw / 2 - 0.0005, yk0, yk1, z0 + 0.0945, z0 + 0.116), 1))
        # the pattern of black keys, from the bass (+X) end: A B C D E F G
        note = (51 - i) % 7
        if note in (0, 2, 3, 5, 6) and i > 0:
            parts.append(role(box(x - kw / 2 - 0.0052, x - kw / 2 + 0.0052, yk0, yk0 + 0.095, z0 + 0.116, z0 + 0.128), 2))
    # music desk
    parts.append(role(move(turn(rbox(0.74, 0.012, 0.20, 0.005), 18.0, "x"), 0.0, f - 0.23, zt - 0.004), 0))
    # the lid, hinged along the bass side, and its prop
    leaf = pad([(x, y) for x, y in outline if y < f - 0.30] or outline, zt + 0.004, zt + 0.026, 0.004)
    parts.append(role(turn(leaf, lid, "y", at=(a, 0.0, zt + 0.004)), 0))
    px, py = -a * 0.30, f - 0.62
    reach = a - px
    c, s = math.cos(math.radians(lid)), math.sin(math.radians(lid))
    parts.append(role(tube([(px - 0.10, py, zt - 0.05), (a - reach * c, py, zt + 0.006 + reach * s)], 0.0085, 20), 0))
    # legs, with casters, and the pedal lyre
    for x, y in ((-a + 0.14, f - 0.12), (a - 0.14, f - 0.12), (a * 0.42, -f + 0.34)):
        parts.append(role(leg((x, y, z0 + 0.006), (x, y, 0.045), 0.052, 0.028, 28), 0))
        parts.append(role(move(turn(lathe([(0, -0.011), (0.021, -0.011), (0.0225, 0.0), (0.021, 0.011), (0, 0.011)], 24), 90.0, "y"), x, y, 0.0225), 3))
        parts.append(role(move(lathe([(0, 0.034), (0.012, 0.034), (0.022, 0.050), (0, 0.050)], 24), x, y), 3))
    for s_ in (1, -1):
        parts.append(role(tube([(s_ * 0.05, f - 0.26, z0 + 0.004), (s_ * 0.075, f - 0.26, 0.10)], 0.012, 20), 0))
    parts.append(role(move(rbox(0.24, 0.10, 0.045, 0.008), 0.0, f - 0.26, 0.065), 0))
    for k in (-1, 0, 1):
        parts.append(role(move(rbox(0.024, 0.12, 0.008, 0.003), k * 0.055, f - 0.165, 0.078), 3))
    return merge(parts)


# piece -> (builder, its roles in slot order, its usual size: width, depth, height)
PIECES: dict[str, tuple[Callable[..., Mesh], tuple[str, ...], tuple[float, float, float]]] = {
    "dining_chair": (dining_chair, ("wood",), (0.46, 0.45, 0.80)),
    "lounge_chair": (lounge_chair, ("wood", "leather"), (0.70, 0.78, 0.80)),
    "sofa": (sofa, ("cloth", "wood", "pillow", "accent"), (2.4, 0.92, 0.74)),
    "bench": (bench, ("wood", "metal", "cloth"), (1.4, 0.38, 0.44)),
    "stool": (stool, ("wood", "leather"), (0.42, 0.42, 0.42)),
    "dining_table": (dining_table, ("wood",), (2.0, 0.92, 0.74)),
    "coffee_table": (coffee_table, ("wood",), (1.05, 0.70, 0.36)),
    "side_table": (side_table, ("wood",), (0.42, 0.42, 0.50)),
    "nightstand": (nightstand, ("wood", "metal"), (0.48, 0.40, 0.50)),
    "desk": (desk, ("wood", "metal"), (1.5, 0.70, 0.74)),
    "bed": (bed, ("wood", "sheet", "cover", "throw", "accent"), (1.6, 2.0, 0.86)),
    "rug": (rug, ("pile",), (2.4, 1.7, 0.014)),
    "pendant": (pendant, ("shade", "glow", "metal"), (0.90, 0.90, 0.36)),
    "paper_lantern": (paper_lantern, ("paper", "metal"), (0.42, 0.42, 1.25)),
    "table_lamp": (table_lamp, ("shade", "wood", "glow"), (0.24, 0.24, 0.30)),
    "bookcase": (bookcase, ("wood", "paper", "book_a", "book_b", "book_c"), (2.4, 0.32, 0.82)),
    "book_stack": (book_stack, ("book_a", "book_b", "book_c", "paper"), (0.28, 0.21, 0.10)),
    "pot": (pot, ("clay", "earth"), (0.46, 0.46, 0.42)),
    "bowl": (bowl, ("clay",), (0.34, 0.34, 0.09)),
    "fruit": (fruit, ("fruit",), (0.24, 0.24, 0.085)),
    "vase": (vase, ("clay",), (0.16, 0.16, 0.30)),
    "log_basket": (log_basket, ("metal", "log"), (0.62, 0.40, 0.62)),
    "screen": (screen, ("wood",), (1.0, 0.115, 0.92)),
    "log_post": (log_post, ("wood",), (0.27, 0.27, 2.0)),
    "grand_piano": (grand_piano, ("lacquer", "ivory", "ebony", "brass"), (1.47, 1.50, 1.00)),
}


# how high up a piece something set on it stands, where that is not its top
SETS_AT = {"bowl": 0.16, "bed": 0.55, "stool": 1.0, "pot": 0.905, "bookcase": 1.0}


def make(piece: str, size: Sequence[float] | None = None, **options) -> Mesh:
    build, _roles, usual = PIECES[piece]
    m = build(tuple(size) if size is not None else usual, **options)
    if m.uv is None:
        m.uv = box_uvs(m)
    if piece != "pendant":  # which hangs from its ceiling end; the rest stand level on their feet
        m = move(m, z=-min(v[2] for v in m.verts))
    return m
