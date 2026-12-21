"""The furniture, lamps and indoor plants of the spec's ``interior``.

Each kind of piece is one component, drawn by architectworks.geom.pieces and
placed as often as it is used. Every piece on the floor is checked against
the building and its neighbours: it must stand wholly on its room's slab,
clear of walls, columns and doors, and not run into another piece.
"""

from __future__ import annotations

import math
from typing import Any

import manifold3d as mf
import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

from architectworks.geom import mesh as g
from architectworks.geom import pieces
from architectworks.geom.xform import matmul, rotation_z, translation
from architectworks.resolve.floors import slab_shapes
from architectworks.resolve.model import Check, Model, Placement, src_dict
from architectworks.resolve.pavilion import camel
from architectworks.spec.model import BuildingSpec
from architectworks.units import to_metres

CATEGORY = "Furnishings"
LYING = {"rug"}  # walked on, and stood on by other furniture
OVERLAP_M3 = 5e-5  # what two solids may share before it counts as a clash: 50 cm3


def blackbody(kelvin: float) -> list[float]:
    """The colour of a lamp at ``kelvin``, linear RGB, its brightest channel
    1 (Tanner Helland's fit, for 1500-8000 K)."""
    t = kelvin / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    gr = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else 0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    srgb = [min(255.0, max(0.0, c)) / 255.0 for c in (r, gr, b)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return [round(c / max(lin), 4) for c in lin]


def collision(mesh: g.Mesh, bend: float | None) -> list[g.Mesh]:
    """A simple convex solid round the piece; round a bent one, a few, side
    by side along the curve."""
    v = np.asarray(mesh.verts, float)
    z0, z1 = float(v[:, 2].min()), float(v[:, 2].max())
    groups = [v]
    if bend:
        a = np.arctan2(v[:, 1], v[:, 0])  # round the wall's centre; the piece's middle is at -90 degrees
        lo, hi = float(a.min()), float(a.max())
        n = max(1, math.ceil((hi - lo) / math.radians(20.0)))
        edge = np.linspace(lo, hi, n + 1)
        groups = [v[(a >= e0 - 0.03) & (a <= e1 + 0.03)] for e0, e1 in zip(edge, edge[1:])]
    out = []
    for pts in groups:
        if len(pts) < 3:
            continue
        hull = MultiPoint(pts[:, :2]).convex_hull.simplify(0.004)
        if not isinstance(hull, Polygon) or hull.area < 1e-5:
            continue
        ring = list(hull.exterior.coords)[:-1]
        solid = g.prism(ring if hull.exterior.is_ccw else ring[::-1], z0, z1)
        if g.is_convex(solid, 1e-6):
            out.append(solid)
    return out


def _solid(mesh: g.Mesh, matrix) -> tuple[mf.Manifold, np.ndarray, np.ndarray]:
    """(the mesh as a solid where it stands, its lowest corner, its highest)."""
    m = np.asarray(matrix, float)
    v = np.asarray(mesh.verts, float) @ m[:3, :3].T + m[:3, 3]
    tris = np.array([(f[0], f[i], f[i + 1]) for f in mesh.faces for i in range(1, len(f) - 1)], np.uint64)
    solid = mf.Manifold(mf.Mesh64(np.ascontiguousarray(v), tris))
    if solid.status() != mf.Error.NoError:
        raise ValueError(f"not a closed solid ({solid.status()})")
    return solid, v.min(0), v.max(0)


def _plan(solid: mf.Manifold) -> Any:
    """What a solid covers in plan."""
    rings = [Polygon(r) for r in solid.project().to_polygons() if len(r) > 2]
    # outlines turn counter-clockwise, holes clockwise
    return unary_union([r.buffer(0) for r in rings if r.exterior.is_ccw]).difference(unary_union([r.buffer(0) for r in rings if not r.exterior.is_ccw]))


class _Building:
    """The building's own parts, as solids made when something comes near."""

    def __init__(self, model: Model) -> None:
        self.parts = []
        self.solids: dict[int, mf.Manifold] = {}
        for p in model.placements:
            if p.category in ("Structure", "Envelope", "Roof") or p.id.startswith("step."):
                mesh = model.components[p.component].mesh
                m = np.asarray(p.matrix, float)
                w = np.asarray(mesh.verts, float) @ m[:3, :3].T + m[:3, 3]
                self.parts.append((p, mesh, w.min(0), w.max(0)))

    def meets(self, solid: mf.Manifold, lo: np.ndarray, hi: np.ndarray) -> list[tuple[float, str]]:
        """(volume shared, part's id) for each part it runs into."""
        out = []
        for k, (p, mesh, a, b) in enumerate(self.parts):
            if np.any(a > hi) or np.any(b < lo):
                continue
            if k not in self.solids:
                self.solids[k] = _solid(mesh, p.matrix)[0]
            vol = (solid ^ self.solids[k]).volume()
            if vol > OVERLAP_M3:
                out.append((vol, p.id))
        return sorted(out, reverse=True)


def expand_interior(spec: BuildingSpec, model: Model) -> dict[str, Any]:
    """Places the pieces; returns what else the renders and the explorer
    need: lamps, plants and standpoints, in metres (Blender's axes)."""
    interior = spec.interior
    prefix = f"SM_{spec.building.code}_Furn"
    mats = spec.types.materials
    datum = spec.levels[spec.datum].elev
    base_src = src_dict(interior.src)
    made: dict[str, tuple[str, g.Mesh, float]] = {}
    for pid, piece in interior.pieces.items():
        if not any(item.piece == pid for room in interior.rooms for item in room.items):
            raise ValueError(f"interior.pieces.{pid}: no room uses it")
        size = tuple(to_metres(v) for v in piece.size) if piece.size else pieces.PIECES[piece.form][2]
        mesh = pieces.make(piece.form, size, **piece.options(to_metres))
        slots = [mats[piece.finish.get(part, interior.finish.get(part))].unreal for part in pieces.PIECES[piece.form][1]]
        hulls = [] if piece.form in LYING | {"pendant"} else collision(mesh, to_metres(piece.bend) if piece.bend else None)
        name = model.unique(f"{prefix}{camel(pid)}", CATEGORY, mesh, slots[0], hulls, True, {**base_src, "type": piece.form, **({"note": piece.note} if piece.note else {})}, slots=slots)
        top = size[2] * pieces.SETS_AT.get(piece.form, 1.0)
        made[pid] = (name, mesh, top)

    slabs = {lv: unary_union(parts) for lv, _t, parts, _f in slab_shapes(spec, model.footprints, model.covered, model.outdoor)} if model.footprints else {}
    building = _Building(model)
    lamps, plants, rooms = [], [], []
    centre: dict[str, tuple[float, float, float]] = {}
    for room in interior.rooms:
        if room.center not in model.points:
            raise ValueError(f"interior.rooms.{room.id}: unknown point {room.center!r}")
        cx, cy = model.points[room.center]
        z_f = to_metres(spec.levels[room.level].elev - datum)
        centre[room.id] = (cx, cy, z_f)
        spots: dict[str, tuple[float, float, float, float]] = {}  # item id -> x, y, foot, top
        standing: list[tuple] = []
        clashes: list[str] = []
        count: dict[str, int] = {}
        for item in room.items:
            name, mesh, top = made[item.piece]
            ox, oy, oz = (spots[item.atop][0], spots[item.atop][1], spots[item.atop][3]) if item.atop else (cx, cy, z_f)
            x, y, z = ox + to_metres(item.at[0]), oy + to_metres(item.at[1]), oz + to_metres(item.up)
            count[item.piece] = count.get(item.piece, 0) + 1
            pid = f"interior.{room.id}.{item.id or item.piece}" + (f".{count[item.piece]}" if item.id is None else "")
            matrix = matmul(translation((x, y, z)), rotation_z(item.turn))
            model.place(Placement(pid, name, CATEGORY, matrix, f"interior.{room.id}", interior.src.basis, interior.src.confidence, model.components[name].source))
            if item.id:
                spots[item.id] = (x, y, z, z + top)
            solid, lo, hi = _solid(mesh, matrix)
            clashes += [f"{pid} runs {vol * 1000:.1f} l into {who}" for vol, who in building.meets(solid, lo, hi)]
            if item.atop is None and item.up == 0 and slabs:
                foot = solid.trim_by_plane((0.0, 0.0, -1.0), -(z_f + 0.02))
                off = _plan(foot).difference(slabs.get(room.level, Polygon()).buffer(0.001)).area
                if off > 1e-4:
                    clashes.append(f"{pid} stands {off:.3f} m2 off the floor")
            if interior.pieces[item.piece].form in LYING:
                continue
            for other, its_id, osolid, olo, ohi in standing:
                if (item.atop is not None and item.atop == its_id) or np.any(olo > hi) or np.any(ohi < lo):
                    continue
                vol = (solid ^ osolid).volume()
                if vol > OVERLAP_M3:
                    clashes.append(f"{pid} runs {vol * 1000:.1f} l into {other}")
            standing.append((pid, item.id, solid, lo, hi))
        for k, plant in enumerate(room.plants):
            ox, oy, oz = (spots[plant.pot][0], spots[plant.pot][1], spots[plant.pot][3]) if plant.pot else (cx, cy, z_f)
            at = [ox + to_metres(plant.at[0]), oy + to_metres(plant.at[1]), oz]
            plants.append({"roof": f"interior_{room.id}_{k}", "model": plant.model, "source": "polyhaven" if plant.polyhaven else "native", "variant": plant.variant, "points": [[*(round(v, 4) for v in at), round(math.radians(plant.turn), 4), plant.scale]]})
        for lamp in room.lamps:
            ox, oy, oz = spots[lamp.lamp][:3] if lamp.lamp else (cx, cy, z_f)
            at = [ox + to_metres(lamp.at[0]), oy + to_metres(lamp.at[1]), oz + to_metres(lamp.up)]
            lamps.append({"room": room.id, "at": [round(v, 4) for v in at], "watts": lamp.watts, "color": blackbody(lamp.kelvin), "kelvin": lamp.kelvin, "radius_m": round(to_metres(lamp.radius), 4)})
        model.checks.append(Check(f"interior.{room.id}", "derived", "conflict" if clashes else "pass", f"{room.name}: " + ("; ".join(clashes) if clashes else f"{len(room.items)} pieces clear of the building and of one another"), {"pieces": len(room.items)}))
        rooms.append({"id": room.id, "name": room.name, "level": room.level, "center": [round(v, 4) for v in centre[room.id]], **({"note": room.note} if room.note else {})})
    views = []
    for v in interior.views:
        cx, cy, z = centre[v.room]
        views.append(
            {
                "id": v.id,
                "label": v.label,
                "room": v.room,
                "eye": [round(c, 4) for c in (cx + to_metres(v.eye[0]), cy + to_metres(v.eye[1]), z + to_metres(v.height))],
                "target": [round(c, 4) for c in (cx + to_metres(v.target[0]), cy + to_metres(v.target[1]), z + to_metres(v.target_height))],
                "lens_mm": v.lens,
                "exposure": interior.exposure + (v.exposure or 0.0),
            }
        )
    return {"rooms": rooms, "views": views, "lamps": lamps, "plants": plants, "source": base_src}
