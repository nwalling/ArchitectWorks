"""Flat roofs between the pavilions, and the skylights that stand on them.

A flat roof's outline is traced on the roof plan from named points (pavilion
vertices, link ends, cores) and a few measured ones. Where another roof rises
above the flat roof, the flat roof is cut back to meet it, so the outline can
run generously into a pavilion and the cone or glass decides where the flat
roof stops. That is how two roofs meet on a building: along the line where
one surface passes through the level of the other.
"""

from __future__ import annotations

import math
import zlib

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

from architectworks.geom import mesh as g
from architectworks.geom.xform import frame, translation
from architectworks.resolve.elements import _material, _z
from architectworks.resolve.floors import extrude
from architectworks.resolve.model import Model, Placement, src_dict
from architectworks.resolve.pavilion import Z, camel
from architectworks.spec.model import BuildingSpec, FlatRoof, FlatRoofSkylight
from architectworks.units import to_metres

MIN_PART_M2 = 0.05


def _point(model: Model, ref, where: str) -> tuple[float, float]:
    if isinstance(ref, str):
        if ref not in model.points:
            raise ValueError(f"{where}: unknown point {ref!r}")
        return model.points[ref]
    return to_metres(ref[0]), to_metres(ref[1])


def _clip_above(poly3: list[tuple[float, float, float]], z: float) -> list[tuple[float, float]]:
    """The part of a planar 3D polygon at or above height z, projected to plan."""
    out: list[tuple[float, float]] = []
    n = len(poly3)
    for i in range(n):
        a, b = poly3[i], poly3[(i + 1) % n]
        a_in, b_in = a[2] >= z, b[2] >= z
        if a_in:
            out.append((a[0], a[1]))
        if a_in != b_in:
            t = (z - a[2]) / (b[2] - a[2])
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def roof_above(model: Model, z: float, skip_element: str) -> shapely.Geometry:
    """Plan region where any roof surface placed so far is at or above z."""
    pieces = []
    for p in model.placements:
        if p.category != "Roof" or p.element == skip_element:
            continue
        mesh = model.components[p.component].mesh
        m = p.matrix
        world = [(m[0][0] * x + m[0][1] * y + m[0][2] * zz + m[0][3], m[1][0] * x + m[1][1] * y + m[1][2] * zz + m[1][3], m[2][0] * x + m[2][1] * y + m[2][2] * zz + m[2][3]) for x, y, zz in mesh.verts]
        if max(v[2] for v in world) < z:
            continue
        for f in mesh.faces:
            pts = _clip_above([world[i] for i in f], z)
            if len(pts) >= 3:
                poly = Polygon(pts)
                if poly.is_valid and poly.area > 1e-9:
                    pieces.append(poly)
    return unary_union(pieces) if pieces else Polygon()


def expand_flat_roof(spec: BuildingSpec, el: FlatRoof, model: Model) -> None:
    prefix = f"SM_{spec.building.code}"
    t = spec.types.components[el.type]
    outline = [_point(model, r, f"{el.id}.outline") for r in el.outline]
    shape = Polygon(outline).buffer(0)
    for c in el.circles:
        shape = shape.union(Point(*_point(model, c.center, f"{el.id}.circles")).buffer(to_metres(c.radius), quad_segs=16))
    drawn = shape.area
    shape_drawn = shape
    model.covered.append(Polygon(outline).buffer(0))  # the drawn outline, not the overhanging circles: the floor under it
    z_top = _z(spec, el.top)
    thick = to_metres(t.thickness)
    # each skylight stands over an opening through the roof and its ceiling
    for sk in el.skylights:
        shape = shape.difference(_skylight_opening(spec, sk)[0])
    if el.trim:
        shape = shape.difference(roof_above(model, z_top, el.id))
    shape = shape.buffer(0)
    parts = list(shape.geoms) if isinstance(shape, MultiPolygon) else [shape]
    parts = [p.simplify(0.002) for p in parts if p.area > MIN_PART_M2]
    if not parts:
        raise ValueError(f"{el.id}: nothing is left of the flat roof after trimming")
    mesh = g.merge(extrude(p, z_top - thick, z_top) for p in parts)
    mat, nanite = _material(spec, el.type)
    t = spec.types.components[el.type]
    lining = spec.types.materials[t.lining].unreal if t.lining else None
    if lining:  # the underside: the ceiling
        mesh = g.lined(mesh, g.facing_down())
    src = src_dict(el.src, type=el.type)
    name = model.unique(f"{prefix}_{camel(el.id)}", "Roof", mesh, mat, [], nanite, src, lining=lining)
    model.place(Placement(f"{el.id}.roof", name, "Roof", translation((0.0, 0.0, 0.0)), el.id, el.src.basis, el.src.confidence, src))
    area = sum(p.area for p in parts)
    model.derived.setdefault("flat_roofs", {})[el.id] = {
        "area_m2": round(area, 3),
        "parts": len(parts),
        "trimmed_m2": round(drawn - area, 3),
        "top_m": round(z_top, 4),
    }
    _flashings(spec, el, parts, z_top, model)
    if el.fascia is not None:
        _flat_fascia(spec, el, shape_drawn, parts, z_top, model)
    for k, sk in enumerate(el.skylights):
        _skylight(spec, el, sk, k, z_top, thick, model)
    if el.living is not None:
        _living_roof(spec, el, parts, z_top, model)


FASCIA_LIP = 0.0254  # the board stands 1" above the roofing
FLASHING_SKIRT = 0.0762  # a flashing collar spreads 3" onto the roof
FLASHING_RISE = 0.0889  # and stands 3 1/2" up the pipe


def _flashings(spec: BuildingSpec, el: FlatRoof, parts: list, z_top: float, model: Model) -> None:
    """A collar where a flue passes up through the roof: it seals the joint,
    so the roofing runs tight to the pipe with nothing open round it."""
    roof = unary_union(parts)
    for fl in spec.elements:
        if getattr(fl, "pattern", None) != "flue" or fl.id not in model.points:
            continue
        t = spec.types.components[fl.type]
        r = to_metres(t.diameter) / 2
        if not _z(spec, fl.base) < z_top < _z(spec, fl.top) - to_metres(t.cap_diameter):
            continue
        cx, cy = model.points[fl.id]
        if not Point(cx, cy).buffer(r + FLASHING_SKIRT).intersects(roof):
            continue
        section = [(r, 0.0), (r + FLASHING_SKIRT, 0.0), (r + 0.012, FLASHING_RISE), (r, FLASHING_RISE)]
        mesh = g.loft([g.radial_section(360.0 * i / 64, section) for i in range(64)], closed=True)
        mat, nanite = _material(spec, fl.type)
        src = src_dict(fl.src, type=fl.type, note="flashing collar where the flue passes through the flat roof")
        name = model.unique(f"SM_{spec.building.code}_{camel(el.id)}_Flashing{camel(fl.id)}", "Roof", mesh, mat, [], nanite, src, uv="cylinder")
        model.place(Placement(f"{el.id}.flashing.{fl.id}", name, "Roof", translation((cx, cy, z_top)), el.id, "rule", "medium", src))


def _flat_fascia(spec: BuildingSpec, el: FlatRoof, drawn, parts: list, z_top: float, model: Model) -> None:
    """A board round the roof's drawn edge. Edges made by cutting the roof
    back under a higher roof lie inside the drawn outline and get none."""
    ft = spec.types.components[el.fascia]
    t_f, d_f = (to_metres(v) for v in ft.section)
    keep_out = drawn.buffer(-0.02)
    bands = []
    for p in parts:
        band = p.buffer(t_f, join_style="mitre").difference(p).difference(keep_out)
        bands += [b for b in (band.geoms if hasattr(band, "geoms") else [band]) if b.area > 1e-4]
    if not bands:
        return
    mesh = g.merge(extrude(b, z_top + FASCIA_LIP - d_f, z_top + FASCIA_LIP) for b in bands)
    mat, nanite = _material(spec, el.fascia)
    src = src_dict(el.src, type=el.fascia)
    name = model.unique(f"SM_{spec.building.code}_{camel(el.id)}_Fascia", "Roof", mesh, mat, [], nanite, src)
    model.place(Placement(f"{el.id}.fascia", name, "Roof", translation((0.0, 0.0, 0.0)), el.id, el.src.basis, el.src.confidence, src))


def ridge_beam(x0: float, x1: float, z: float, width: float, depth: float, over: float, lift: float, steps: int = 8) -> g.Mesh:
    """A beam along x from x0 - over to x1 + over, its underside at height z,
    straight between x0 and x1 and curving up by ``lift`` toward each tip."""
    xs = [x0 - over * (1 - i / steps) for i in range(steps)] + [x0 + (x1 - x0) * i / 4 for i in range(5)] + [x1 + over * (i + 1) / steps for i in range(steps)]

    def centre(x: float) -> tuple[float, float]:
        if over <= 0 or x0 <= x <= x1:
            return z + depth / 2, 0.0
        s = (x0 - x) / over if x < x0 else (x - x1) / over
        slope = 2 * lift * s / over * (-1 if x < x0 else 1)
        return z + depth / 2 + lift * s * s, slope

    sections = []
    for x in xs:
        zc, dz = centre(x)
        t = math.hypot(1.0, dz)
        nx, nz = -dz / t, 1.0 / t  # up, square to the beam
        sections.append([(x + a * nx * depth / 2, b * width / 2, zc + a * nz * depth / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return g.loft(sections)


def _skylight_frame(sk: FlatRoofSkylight) -> tuple[tuple[float, float], tuple[float, float, float], tuple[float, float, float], float]:
    """Plan origin, ridge and cross directions of a skylight's local frame,
    and how far its footprint runs to either side of the local x axis (its
    footprint is 0..L along x and -h..h (gable) or 0..W (shed) across)."""
    L, W = to_metres(sk.length), to_metres(sk.width)
    a = math.radians(sk.axis)
    xdir = (math.cos(a), math.sin(a), 0.0)
    ydir = (-math.sin(a), math.cos(a), 0.0)
    off_y = 0.0 if sk.form == "gable" else W / 2
    cx, cy = to_metres(sk.center[0]), to_metres(sk.center[1])
    origin = (cx - xdir[0] * L / 2 - ydir[0] * off_y, cy - xdir[1] * L / 2 - ydir[1] * off_y)
    return origin, xdir, ydir, off_y


def _skylight_rects(spec: BuildingSpec, sk: FlatRoofSkylight) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """The skylight's footprint and the clear opening inside its curb, in its
    local frame."""
    L, W = to_metres(sk.length), to_metres(sk.width)
    fw = to_metres(spec.types.components[sk.frame].section[0])
    y0, y1 = (-W / 2, W / 2) if sk.form == "gable" else (0.0, W)
    outer = [(0.0, y0), (L, y0), (L, y1), (0.0, y1)]
    inner = [(fw, y0 + fw), (L - fw, y0 + fw), (L - fw, y1 - fw), (fw, y1 - fw)]
    return outer, inner


def _skylight_opening(spec: BuildingSpec, sk: FlatRoofSkylight) -> tuple[Polygon, Polygon]:
    """Plan polygons (world) of the skylight's footprint, which is cut out of
    the roof, and of the clear opening inside its curb."""
    origin, xdir, ydir, _ = _skylight_frame(sk)

    def world(pts):
        return Polygon([(origin[0] + xdir[0] * x + ydir[0] * y, origin[1] + xdir[1] * x + ydir[1] * y) for x, y in pts])

    outer, inner = _skylight_rects(spec, sk)
    return world(outer), world(inner)


def _skylight(spec: BuildingSpec, el: FlatRoof, sk: FlatRoofSkylight, k: int, z_roof: float, roof_thick: float, model: Model) -> None:
    """Built in a local frame: x along the ridge, y across it, z up from the
    roof; then turned and moved onto the roof. The roof is open under it; a
    curb the depth of the roof lines the opening, and the glass and the ends
    stand on the curb, so from the room below one looks straight up through
    the glass."""
    prefix = f"SM_{spec.building.code}"
    L, W, R = to_metres(sk.length), to_metres(sk.width), to_metres(sk.rise)
    glass_t = spec.types.components[sk.type]
    frame_t = spec.types.components[sk.frame]
    th = to_metres(glass_t.thickness)
    fw, fd = (to_metres(v) for v in frame_t.section)
    over, lift = to_metres(sk.beam_overhang), to_metres(sk.beam_lift)
    if sk.form == "gable":
        h = W / 2
        slope = math.atan2(R, h)
        up_s, up_n = (0.0, -math.sin(slope), math.cos(slope)), (0.0, math.sin(slope), math.cos(slope))
        glass = g.merge([
            g.plate([(fw, -h, 0.0), (L - fw, -h, 0.0), (L - fw, 0.0, R), (fw, 0.0, R)], th, up=up_s),
            g.plate([(fw, 0.0, R), (L - fw, 0.0, R), (L - fw, h, 0.0), (fw, h, 0.0)], th, up=up_n),
        ])
        tri = [(-h, 0.0), (h, 0.0), (0.0, R)]
        ridge_y = 0.0
        parts = []
    else:
        slope = math.atan2(R, W)
        glass = g.plate([(fw, 0.0, 0.0), (L - fw, 0.0, 0.0), (L - fw, W, R), (fw, W, R)], th, up=(0.0, -math.sin(slope), math.cos(slope)))
        tri = [(0.0, 0.0), (W, 0.0), (W, R)]
        ridge_y = W
        parts = [g.box(fw, L - fw, W - fw, W, 0.0, R)]  # the back
    end = g.prism(tri, 0.0, fw).transformed(lambda v: (v[2], v[0], v[1]))
    parts += [end, end.transformed(lambda v: (v[0] + L - fw, v[1], v[2]))]
    parts.append(ridge_beam(0.0, L, R, fw, fd, over, lift).transformed(lambda v: (v[0], v[1] + ridge_y, v[2])))
    outer, inner = _skylight_rects(spec, sk)
    parts.append(extrude(Polygon(outer, [inner]), -roof_thick, 0.0))  # the curb
    origin, xdir, ydir, _ = _skylight_frame(sk)
    m = frame((origin[0], origin[1], z_roof), xdir, ydir, Z)
    src = src_dict(sk.src or el.src)
    gm, gn = _material(spec, sk.type)
    fm, fn = _material(spec, sk.frame)
    base = f"{prefix}_{camel(el.id)}_Skylight{k}"
    for part, mesh, mat, nan in (("glass", glass, gm, gn), ("frame", g.merge(parts), fm, fn)):
        name = model.unique(f"{base}{camel(part)}", "Roof", mesh, mat, [], nan, src)
        model.place(Placement(f"{el.id}.skylight{k}.{part}", name, "Roof", m, el.id, (sk.src or el.src).basis, (sk.src or el.src).confidence, src))


def _living_roof(spec: BuildingSpec, el: FlatRoof, parts: list, z_top: float, model: Model) -> None:
    """Plants set into a green roof, in drifts: on the roof as trimmed, kept
    clear of its edges, of the flue flashings and skylight curbs, and of
    where a higher roof's eave comes down onto it. Positions are worked out
    here, so the renders and the web copy plant the same roof."""
    lv = el.living
    margin, eave = to_metres(lv.margin), to_metres(lv.eave)
    roof = unary_union(parts)
    room = roof.buffer(-margin)
    above = roof_above(model, z_top + 1e-3, el.id)
    if not above.is_empty:
        room = room.difference(above.buffer(eave))
    for p in model.placements:
        if p.element == el.id and (".flashing." in p.id):
            room = room.difference(Point(p.matrix[0][3], p.matrix[1][3]).buffer(0.25 + margin))
    for sk in el.skylights:
        room = room.difference(_skylight_opening(spec, sk)[0].buffer(margin))
    room = room.buffer(0)
    area = room.area
    counts: dict[str, int] = {}
    if area <= 0:
        model.derived["flat_roofs"][el.id]["living"] = {"plantable_m2": 0.0, "plants": counts}
        return
    rng = np.random.default_rng([lv.seed, zlib.crc32(el.id.encode())])
    contains = prep(room).contains
    x0, y0, x1, y1 = room.bounds
    placed: list[tuple[float, float]] = []
    all_mids: list[tuple[float, float]] = []
    for plant in lv.plants:
        want = int(round(plant.per_m2 * area))
        sp, drift = to_metres(plant.spacing), to_metres(plant.drift)
        def a_mid():
            """A drift's middle, the best of a few tries: as far as can be
            from every drift so far, so the drifts spread over the whole
            roof and the kinds of plant interleave."""
            best, best_d = None, -1.0
            for _ in range(12):
                for _ in range(100):
                    q = (rng.uniform(x0, x1), rng.uniform(y0, y1))
                    if contains(Point(q)):
                        break
                else:
                    continue
                d = min(((q[0] - a) ** 2 + (q[1] - b) ** 2 for a, b in all_mids), default=1e9)
                if d > best_d:
                    best, best_d = q, d
            if best is not None:
                all_mids.append(best)
            return best

        mids = []
        if drift > 0:
            k = max(1, round(want / max(3.0, min(25.0, 0.4 * (drift / max(sp, 0.05)) ** 2))))
            mids = [q for q in (a_mid() for _ in range(k)) if q is not None]
            if not mids:
                continue
        pts: list[list[float]] = []
        misses = 0
        for _ in range(want * 60):
            if len(pts) >= want:
                break
            if drift > 0 and misses >= 40:  # this drift is full: start another
                q = a_mid()
                if q is not None:
                    mids.append(q)
                misses = 0
            misses += 1
            if drift > 0:
                cx, cy = mids[rng.integers(0, len(mids))]
                q = (cx + rng.normal(0, drift / 4), cy + rng.normal(0, drift / 4))
            else:
                q = (rng.uniform(x0, x1), rng.uniform(y0, y1))
            if not contains(Point(q)):
                continue
            if sp > 0 and any((q[0] - a) ** 2 + (q[1] - b) ** 2 < sp * sp for a, b in placed):
                continue
            placed.append(q)
            misses = 0
            lo, hi = plant.scale
            pts.append([round(q[0], 4), round(q[1], 4), round(z_top, 4), round(float(rng.uniform(0, 2 * math.pi)), 4), round(float(rng.uniform(lo, hi)), 4)])
        if pts:
            model.roof_planting.append({"roof": el.id, "model": plant.model, "source": "polyhaven" if plant.polyhaven else "native", "points": pts})
        counts[plant.model] = counts.get(plant.model, 0) + len(pts)
    model.derived["flat_roofs"][el.id]["living"] = {"plantable_m2": round(area, 3), "plants": counts}
