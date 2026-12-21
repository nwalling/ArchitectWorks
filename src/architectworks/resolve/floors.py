"""Floor slabs: one per level, from the footprints of every element on it.

Footprints on a level are unioned; gaps narrower than twice ``floors.gap_fill``
are closed (the corridors and halls between pavilions), but only where a roof
covers the gap, so an open court between rooms stays open ground; then every
other level's footprints are cut away, so a sunken room keeps its own lower
slab, and so are the decks, which run in to the glass over the slab's lip.
``floors.patches`` add floor where no footprint reaches, and ``floors.steps``
the steps between two levels. A slab type's ``lining`` is its floor finish.
"""

from __future__ import annotations

from collections import defaultdict

import shapely
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from architectworks.geom import mesh as g
from architectworks.geom.xform import translation
from architectworks.resolve.model import Footprint, Model, Placement, src_dict
from architectworks.resolve.pavilion import camel
from architectworks.spec.model import BuildingSpec
from architectworks.units import to_metres


def extrude(poly: Polygon, z0: float, z1: float) -> g.Mesh:
    """A polygon with holes as a closed solid: constrained Delaunay caps,
    quads around every ring."""
    poly = shapely.set_precision(poly, 1e-6)
    tris = shapely.constrained_delaunay_triangles(poly)
    verts: list[g.Vec3] = []
    index: dict[tuple[float, float, float], int] = {}

    def vid(x: float, y: float, z: float) -> int:
        key = (round(x, 6), round(y, 6), z)
        if key not in index:
            index[key] = len(verts)
            verts.append((key[0], key[1], z))
        return index[key]

    faces: list[tuple[int, ...]] = []
    for tri in tris.geoms:
        (ax, ay), (bx, by), (cx, cy) = list(tri.exterior.coords)[:3]
        if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0:
            (bx, by), (cx, cy) = (cx, cy), (bx, by)
        faces.append((vid(ax, ay, z1), vid(bx, by, z1), vid(cx, cy, z1)))
        faces.append((vid(ax, ay, z0), vid(cx, cy, z0), vid(bx, by, z0)))
    rings = [poly.exterior, *poly.interiors]
    for i_ring, ring in enumerate(rings):
        pts = list(ring.coords)[:-1]
        ccw = Polygon(pts).exterior.is_ccw
        outer = i_ring == 0  # exterior counter-clockwise, holes clockwise
        if ccw != outer:
            pts = pts[::-1]
        for i in range(len(pts)):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
            faces.append((vid(x0, y0, z0), vid(x1, y1, z0), vid(x1, y1, z1), vid(x0, y0, z1)))
    return g.Mesh(verts, faces, [0] * len(faces)).oriented_outward()


def slab_shapes(spec: BuildingSpec, footprints: list, covered: list | None = None, outdoor: list | None = None) -> list[tuple[str, str, list[Polygon], list]]:
    """(level, slab type, polygons, footprints) for every slab: the union of
    the footprints on a level, narrow gaps closed (only within ``covered``,
    the plan areas under a roof, when given), other levels and the
    ``outdoor`` areas (decks) cut away."""
    gap = to_metres(spec.floors.gap_fill)
    by_level: dict[tuple[str, str], list] = defaultdict(list)
    for fp in footprints:
        by_level[(fp.level, fp.slab_type)].append(fp)
    raw = {key: unary_union([fp.polygon for fp in fps]) for key, fps in by_level.items()}
    out = []
    for (level, slab_type), fps in sorted(by_level.items()):
        shape = raw[(level, slab_type)]
        if gap > 0:
            closed = shape.buffer(gap, quad_segs=8, join_style="mitre").buffer(-gap, quad_segs=8, join_style="mitre")
            if covered:
                closed = closed.intersection(unary_union(covered))
            shape = closed.union(shape)
        others = [raw[k] for k in raw if k[0] != level]
        if others:
            shape = shape.difference(unary_union(others))
        shape = shape.buffer(0)
        if outdoor:
            shape = shape.difference(unary_union(outdoor))
        parts = list(shape.geoms) if isinstance(shape, MultiPolygon) else [shape]
        out.append((level, slab_type, [p.simplify(0.002) for p in parts if p.area > 0.05], fps))
    return out


def _outline(model: Model, points) -> Polygon:
    pts = []
    for ref in points:
        if isinstance(ref, str):
            if ref not in model.points:
                raise ValueError(f"floors: unknown point {ref!r}")
            pts.append(model.points[ref])
        else:
            pts.append((to_metres(ref[0]), to_metres(ref[1])))
    return Polygon(pts).buffer(0)


def patch_floors(spec: BuildingSpec, model: Model) -> None:
    """The spec's floor patches as footprints of their own, each less what a
    slab or a deck already covers."""
    for patch in spec.floors.patches:
        laid = [p for _lv, _t, parts, _fps in slab_shapes(spec, model.footprints, model.covered, model.outdoor) for p in parts]
        shape = _outline(model, patch.outline).difference(unary_union([*laid, *model.outdoor]))
        parts = [p for p in (shape.geoms if isinstance(shape, MultiPolygon) else [shape]) if p.area > 0.005]
        if not parts:
            raise ValueError(f"floors.patches.{patch.id}: the floor already covers it")
        # a hair over its edges, so that it joins the slab it meets
        shape = unary_union([p.buffer(0.002, join_style="mitre") for p in parts])
        hulls = [list(t.exterior.coords)[:-1] for p in parts for t in shapely.constrained_delaunay_triangles(p.simplify(0.01)).geoms]
        hulls = [h if Polygon(h).exterior.is_ccw else h[::-1] for h in hulls]
        model.footprints.append(Footprint(f"floors.{patch.id}", patch.level, patch.type, shape, hulls, src_dict(patch.src, type=patch.type)))


EDGE_WIDTH = 0.1016  # m: a slab's turned-down edge, 4"


def turn_down_edges(spec: BuildingSpec, model: Model, shapes: list) -> None:
    """Where a slab ends over a lower floor, its edge turned down to that
    floor: otherwise the ground under the house shows between the two."""

    def top(level: str) -> float:
        return to_metres(spec.levels[level].elev - spec.levels[spec.datum].elev)

    for high, high_type, high_parts, _ in shapes:
        for low, low_type, low_parts, _ in shapes:
            if top(low) >= top(high):
                continue
            t, m = spec.types.components[high_type], spec.types.materials[spec.types.components[high_type].material]
            under = top(high) - to_metres(t.thickness)
            foot = top(low) - to_metres(spec.types.components[low_type].thickness)
            lower = unary_union(low_parts)
            # a hair more than the width, so that hairline gaps between the two do not count
            strip = unary_union(high_parts).intersection(lower.buffer(EDGE_WIDTH + 0.004, join_style="mitre")).difference(lower.buffer(0.004, join_style="mitre")).simplify(0.002)
            strips = [q for q in getattr(strip, "geoms", [strip]) if isinstance(q, Polygon) and q.area > EDGE_WIDTH * 0.05]
            if not strips:
                continue
            mesh = g.merge(extrude(q, 0.0, under - foot) for q in strips)
            hulls = [g.prism(c if Polygon(c).exterior.is_ccw else c[::-1], 0.0, under - foot) for q in strips for tri in shapely.constrained_delaunay_triangles(q.simplify(0.01)).geoms for c in [list(tri.exterior.coords)[:-1]]]
            src = {"basis": "rule", "note": f"the edge of {high} turned down to {low}", "type": high_type}
            name = model.unique(f"SM_{spec.building.code}_FloorEdge{camel(high)}{camel(low)}", "Ground", mesh, m.unreal, hulls if t.collision else [], not m.translucent, src)
            model.place(Placement(f"floor_edge.{high}.{low}", name, "Ground", translation((0.0, 0.0, foot)), "floors", "rule", "low", src))


def build_steps(spec: BuildingSpec, model: Model) -> None:
    for step in spec.floors.steps:
        t = spec.types.components[step.type]
        m = spec.types.materials[t.material]
        shape = _outline(model, step.outline)
        x, y = shape.centroid.x, shape.centroid.y
        shape = translate(shape, -x, -y)
        up = to_metres(step.up)
        mesh = extrude(shape, 0.0, up)
        lining = spec.types.materials[t.lining].unreal if t.lining else None
        if lining:
            mesh = g.lined(mesh, g.facing_up())
        hull = g.prism(list(shape.convex_hull.exterior.coords)[:-1], 0.0, up)
        src = src_dict(step.src, type=step.type)
        name = model.unique(f"SM_{spec.building.code}_Step{camel(step.id)}", "Ground", mesh, m.unreal, [hull] if t.collision else [], not m.translucent, src, lining=lining)
        z_f = to_metres(spec.levels[step.level].elev - spec.levels[spec.datum].elev)
        model.place(Placement(f"step.{step.id}", name, "Ground", translation((x, y, z_f)), "floors", step.src.basis, step.src.confidence, src))


def build_floors(spec: BuildingSpec, model: Model) -> None:
    if not model.footprints:
        return
    patch_floors(spec, model)
    prefix = f"SM_{spec.building.code}"
    gap = to_metres(spec.floors.gap_fill)
    shapes = slab_shapes(spec, model.footprints, model.covered, model.outdoor)
    for level, slab_type, parts, fps in shapes:
        t = spec.types.components[slab_type]
        z_f = to_metres(spec.levels[level].elev - spec.levels[spec.datum].elev)
        thick = to_metres(t.thickness)
        mesh = g.merge(extrude(p, -thick, 0.0) for p in parts)
        hulls = []
        for fp in fps:
            for outline in fp.hulls:
                hull = g.prism(outline, -thick, 0.0)
                if g.is_convex(hull, 1e-6):
                    hulls.append(hull)
        m = spec.types.materials[t.material]
        lining = spec.types.materials[t.lining].unreal if t.lining else None
        if lining:
            mesh = g.lined(mesh, g.facing_up())
        name = model.unique(f"{prefix}_Slab{camel(level)}", "Ground", mesh, m.unreal, hulls if t.collision else [], not m.translucent, {"basis": "rule", "note": f"union of {len(fps)} footprints on {level}", "type": slab_type}, lining=lining)
        basis = "assumed" if gap > 0 or any(fp.source.get("basis") == "assumed" for fp in fps) else "rule"
        model.place(
            Placement(
                id=f"slab.{level}",
                component=name,
                category="Ground",
                matrix=translation((0.0, 0.0, z_f)),
                element="floors",
                basis=basis,
                confidence="medium" if basis == "rule" else "low",
                source={"basis": basis, "note": f"footprints of {', '.join(fp.element for fp in fps)}" + (f"; gaps under {2 * gap:.2f} m closed" + (" where roofed" if model.covered else "") if gap > 0 else "")},
            )
        )
        model.derived.setdefault("floors", {})[level] = {"area_m2": round(sum(p.area for p in parts), 3), "parts": len(parts)}
    turn_down_edges(spec, model, shapes)
    build_steps(spec, model)
