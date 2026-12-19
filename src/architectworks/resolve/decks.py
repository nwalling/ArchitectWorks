"""Low decks outside the glazed walls, their tops at the floor.

A run is a chain of points along the glazing line. Each stretch of it gets a
zone: the band out to the deck's width, mitred on the bisector where the
chain turns and square at the chain's ends, less the floor slab and any zone
already laid. Boards run along each stretch, laid from the outer edge in so
the board you see at the edge is whole; the last one is ripped to meet the
slab. Boards of neighbouring stretches meet on the mitre like a picture
frame. The boards start at the glass: the floor slab's lip outside the
glazing line is decked over, and the slab is cut back under the deck. A rim board runs under the outer edge, down into the ground, so the
deck reads as a crisp step rather than planks floating over the dirt.
"""

from __future__ import annotations

import math

from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

from architectworks.geom import mesh as g
from architectworks.geom.xform import frame
from architectworks.resolve.floors import extrude, slab_shapes
from architectworks.resolve.model import Model, Placement, src_dict
from architectworks.resolve.pavilion import camel
from architectworks.spec.model import BuildingSpec, Deck
from architectworks.units import to_metres

MIN_BOARD_M = 0.012  # a ripped board narrower than this is left out
MIN_MITRE_COS = 0.35  # sharper turns than this end square instead of mitred
SAMPLE_M = 0.6  # how far out from the glazing line the outside is tested
LAP_M = 0.3  # the slab's lip within this of the glazing line is decked over (the slab is cut back to the glass)


def _polys(shape) -> list[Polygon]:
    if shape.is_empty:
        return []
    if isinstance(shape, Polygon):
        return [shape]
    return [p for p in getattr(shape, "geoms", []) if isinstance(p, Polygon)]


def _unit(x: float, y: float) -> tuple[float, float]:
    n = math.hypot(x, y)
    return x / n, y / n


def run_zones(pts: list[tuple[float, float]], side: int, width: float, end_dirs: dict[int, tuple[float, float]] | None = None) -> list[Polygon]:
    """Mitred bands, one per stretch, ``width`` out from the chain on ``side``
    (+1 left of travel, -1 right). ``end_dirs`` gives, for either end of the
    chain, a direction to cut that end along instead of square."""
    end_dirs = end_dirs or {}
    dirs = [_unit(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
    normals = [(-side * dy, side * dx) for dx, dy in dirs]

    def corner(i_vertex: int, n_here: tuple[float, float]) -> tuple[float, float]:
        """Outer corner of the band at a vertex, on the mitre when two stretches meet there."""
        (px, py) = pts[i_vertex]
        others = [normals[j] for j in (i_vertex - 1, i_vertex) if 0 <= j < len(normals)]
        if len(others) == 2:
            mx, my = _unit(others[0][0] + others[1][0], others[0][1] + others[1][1])
            c = mx * n_here[0] + my * n_here[1]
            if c >= MIN_MITRE_COS:
                return px + mx * width / c, py + my * width / c
        elif i_vertex in end_dirs:
            ux, uy = end_dirs[i_vertex]
            c = ux * n_here[0] + uy * n_here[1]
            if c >= MIN_MITRE_COS:
                return px + ux * width / c, py + uy * width / c
        return px + n_here[0] * width, py + n_here[1] * width

    zones = []
    for i, n in enumerate(normals):
        a, b = pts[i], pts[i + 1]
        zones.append(Polygon([a, b, corner(i + 1, n), corner(i, n)]).buffer(0))
    return zones


def expand_deck(spec: BuildingSpec, el: Deck, model: Model) -> None:
    prefix = f"SM_{spec.building.code}"
    datum = spec.levels[spec.datum].elev
    z_f = to_metres(spec.levels[el.floor].elev - datum)
    t = spec.types.components[el.type]
    board_w, board_t = (to_metres(v) for v in t.section)
    gap = to_metres(el.gap)
    width = to_metres(el.width)
    m = spec.types.materials[t.material]
    src = src_dict(el.src, type=el.type)

    def point(ref) -> tuple[float, float]:
        if isinstance(ref, str):
            if ref not in model.points:
                raise ValueError(f"{el.id}: unknown point {ref!r}")
            return model.points[ref]
        return to_metres(ref[0]), to_metres(ref[1])

    slab = unary_union([p for _lv, _t, parts, _fps in slab_shapes(spec, model.footprints, model.covered) for p in parts] + [fp.polygon for fp in model.footprints])
    laid = Polygon()
    for i_run, run in enumerate(el.runs):
        pts = [point(r) for r in run]
        # the deck lies on the side of the chain away from the slab
        score = 0
        for a, b in zip(pts, pts[1:]):
            dx, dy = _unit(b[0] - a[0], b[1] - a[1])
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            left = slab.contains(Polygon([(mx - dy * SAMPLE_M + ex, my + dx * SAMPLE_M + ey) for ex, ey in ((-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01))]))
            right = slab.contains(Polygon([(mx + dy * SAMPLE_M + ex, my - dx * SAMPLE_M + ey) for ex, ey in ((-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01))]))
            score += int(right) - int(left)
        if score == 0:
            raise ValueError(f"{el.id}: run {i_run} has slab on both sides or neither; cannot tell which side is outside")
        side = 1 if score > 0 else -1

        # ends cut on a pavilion's radial line through the end vertex
        end_dirs = {}
        for i_end, ref in ((0, run[0]), (len(run) - 1, run[-1])):
            if isinstance(ref, str) and ref in el.radial_ends:
                cx, cy = point(ref.rsplit(".", 1)[0])
                end_dirs[i_end] = _unit(pts[i_end][0] - cx, pts[i_end][1] - cy)

        run_area = []
        for i_zone, zone in enumerate(run_zones(pts, side, width, end_dirs)):
            lip = zone.intersection(run_zones(pts[i_zone : i_zone + 2], side, LAP_M)[0])
            zone = zone.difference(slab.difference(lip)).difference(laid)
            zone = unary_union([p for p in _polys(zone) if p.area > 1e-4])
            if zone.is_empty:
                continue
            laid = laid.union(zone)
            run_area.append(zone)
            # a frame with the stretch along +X, outward +Y, origin mid-stretch on the glazing line
            a, b = pts[i_zone], pts[i_zone + 1]
            dx, dy = _unit(b[0] - a[0], b[1] - a[1])
            nx, ny = -side * dy, side * dx
            ux, uy = ny, -nx  # x = y cross z
            ox, oy = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            local = affinity.affine_transform(zone, [ux, uy, nx, ny, -(ox * ux + oy * uy), -(ox * nx + oy * ny)])
            _x0, v_min, _x1, v_max = local.bounds
            span = width - v_min
            count = max(1, math.ceil((span + gap) / (board_w + gap) - 1e-6))
            boards: list[Polygon] = []
            for k in range(count):
                v_hi = width - k * (board_w + gap)
                v_lo = v_hi - board_w if k < count - 1 else v_min - 1.0
                strip = local.intersection(box(-1e3, v_lo, 1e3, v_hi))
                boards += [p for p in _polys(strip) if p.area > 1e-5 and p.bounds[3] - p.bounds[1] >= MIN_BOARD_M]
            if not boards:
                continue
            mesh = g.merge(extrude(p, -board_t, 0.0) for p in boards)
            # collision: each board's convex hull, rid of the hairline edges a clip can leave
            hulls = [g.prism(list(p.convex_hull.simplify(0.002).exterior.coords)[:-1], -board_t, 0.0) for p in boards] if t.collision else []
            hulls = [h for h in hulls if g.is_convex(h, 1e-6)]
            name = model.shared(prefix, f"{camel(el.id)}_Boards", "Structure", mesh, m.unreal, hulls, not m.translucent, src)
            model.place(Placement(f"{el.id}.deck.{i_run}.{i_zone}", name, "Structure", frame((ox, oy, z_f), (ux, uy, 0.0), (nx, ny, 0.0), (0.0, 0.0, 1.0)), el.id, el.src.basis, el.src.confidence, src))

        if el.rim and run_area:
            rt = spec.types.components[el.rim]
            rim_w, rim_d = (to_metres(v) for v in rt.section)
            area = unary_union(run_area)
            inner = area.union(slab).buffer(-rim_w, join_style="mitre", mitre_limit=10.0)
            band = unary_union([p for p in _polys(area.difference(inner)) if p.area > 1e-5])
            if not band.is_empty:
                rm = spec.types.materials[rt.material]
                mesh = g.merge(extrude(p, -board_t - rim_d, -board_t) for p in _polys(band))
                name = model.unique(f"{prefix}_{camel(el.id)}_Rim{i_run}", "Structure", mesh, rm.unreal, [], not rm.translucent, src_dict(el.src, type=el.rim))
                model.place(Placement(f"{el.id}.deck.rim.{i_run}", name, "Structure", frame((0.0, 0.0, z_f), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), el.id, el.src.basis, el.src.confidence, src_dict(el.src, type=el.rim)))

    if not laid.is_empty:
        model.outdoor.append(laid)
        model.derived.setdefault("decks", {})[el.id] = {"area_m2": round(laid.area, 3), "runs": len(el.runs), "board_m": [round(board_w, 4), round(board_t, 4)]}


__all__ = ["expand_deck", "run_zones"]
