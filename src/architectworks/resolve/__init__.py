"""Spec -> resolved model: components with meshes, placements with exact
transforms, and the cross-checks. Pure Python; no Blender."""

from __future__ import annotations

from typing import Any

from architectworks import __version__
from architectworks.geom import mesh as g
from architectworks.geom.xform import frame, rotation_z, matmul, translation
from architectworks.resolve.checks import run_spec_checks
from architectworks.resolve.clean import fit_pieces
from architectworks.resolve.decks import expand_deck
from architectworks.resolve.model import CATEGORIES, Model, Placement
from architectworks.resolve.elements import expand_flue, expand_link, expand_member, expand_round_mass, expand_stone_ring
from architectworks.resolve.floors import build_floors, slab_shapes
from architectworks.resolve.interior import expand_interior
from architectworks.resolve.pavilion import expand_pavilion
from architectworks.resolve.roofs import expand_flat_roof
from architectworks.site import resolve_site
from architectworks.spec.model import BuildingSpec
from architectworks.units import to_metres

MARKER_MATERIAL = {"unreal": "M_AW_Marker", "color": "#e0b000", "translucent": False, "opacity": 1.0}
# Where the handedness marker stands, in Blender space (metres, degrees about Z).
MARKER_AT = (-6.0, 9.0, 0.0)
MARKER_YAW = 30.0


EXPANDERS = {
    "radial_pavilion": expand_pavilion,
    "stone_ring": expand_stone_ring,
    "round_mass": expand_round_mass,
    "link": expand_link,
    "flue": expand_flue,
    "flat_roof": expand_flat_roof,
    "member": expand_member,
    "deck": expand_deck,
}
# Links refer to points other elements define; flat roofs are trimmed by
# every roof placed before them; decks keep off the floor slabs, so they wait
# for every footprint. Links, then flat roofs, then decks.
ORDER = {"link": 1, "member": 1, "flat_roof": 2, "deck": 3}


def marker_mesh() -> tuple[g.Mesh, list[g.Mesh]]:
    """An L on the ground with a post at its corner: 2.0 m along +X, 1.0 m along
    +Y, 1.5 m up. Every axis has a different extent and nothing is symmetric,
    so a swapped, mirrored or rotated import shows up in the bounds."""
    parts = [
        g.box(0.0, 2.0, 0.0, 0.2, 0.0, 0.2),
        g.box(0.0, 0.2, 0.2, 1.0, 0.0, 0.2),
        g.box(0.0, 0.2, 0.0, 0.2, 0.2, 1.5),
    ]
    return g.merge(parts), parts


def _hex_to_rgba(color: str, opacity: float) -> list[float]:
    c = color.lstrip("#")
    return [round(int(c[i : i + 2], 16) / 255.0, 4) for i in (0, 2, 4)] + [opacity]


def resolve(spec: BuildingSpec, *, marker: bool = True) -> dict[str, Any]:
    model = Model()
    model.checks.extend(run_spec_checks(spec))
    for name, cp in spec.control.items():
        model.points[name] = (to_metres(cp.at[0]), to_metres(cp.at[1]))
    for el in sorted(spec.elements, key=lambda e: ORDER.get(e.pattern, 0)):
        EXPANDERS[el.pattern](spec, el, model)
    # where elements meet, cut the pieces to fit round one another
    fit_pieces(model, {el.id: model.points[el.id] for el in spec.elements if el.pattern == "radial_pavilion"})
    build_floors(spec, model)
    interior = expand_interior(spec, model) if spec.interior else None
    planted = [*model.roof_planting, *(interior.pop("plants") if interior else [])]
    slabs = [(level, p) for level, _type, parts, _fps in slab_shapes(spec, model.footprints, model.covered, model.outdoor) for p in parts] if model.footprints else []
    grade = spec.levels[spec.site.grade].elev if spec.site else None
    site = resolve_site(spec, model.footprints, model.points, model.outdoor, planted, [p for _, p in slabs], [p for level, p in slabs if grade is not None and spec.levels[level].elev < grade])

    # wood grain along every beam and board
    grained = {m.unreal for m in spec.types.materials.values() if m.texture and m.texture.grain}
    for c in model.components.values():
        if c.uv == "box" and c.mesh.uv is None and grained.intersection(c.material_slots):
            c.mesh.uv = g.along_uvs(c.mesh)

    materials = {
        m.unreal: {
            "color": _hex_to_rgba(m.color, m.opacity),
            "translucent": m.translucent,
            **({"pattern": m.pattern} if m.pattern else {}),
            "metallic": m.metallic,
            **({"roughness": m.roughness} if m.roughness is not None else {}),
            "transmission": m.transmission,
            "ior": m.ior,
            **({"glow": m.glow} if m.glow else {}),
        }
        for m in spec.types.materials.values()
    }
    if marker:
        mesh, parts = marker_mesh()
        name = model.unique(f"SM_{spec.building.code}_AW_HandednessMarker", "Fixtures", mesh, MARKER_MATERIAL["unreal"], parts, True, {"basis": "rule", "note": "pipeline test piece, not part of the building"})
        materials[MARKER_MATERIAL["unreal"]] = {"color": _hex_to_rgba(MARKER_MATERIAL["color"], 1.0), "translucent": False}
        model.place(
            Placement(
                id="aw.handedness_marker",
                component=name,
                category="Fixtures",
                matrix=matmul(translation(MARKER_AT), rotation_z(MARKER_YAW)),
                element="aw",
                basis="rule",
                confidence="high",
                source={"basis": "rule", "note": "asymmetric test piece for the Unreal import test"},
            )
        )

    order = {c: i for i, c in enumerate(CATEGORIES)}
    components = sorted(model.components.values(), key=lambda c: (order[c.category], c.name))
    return {
        "format": "architectworks.resolved",
        "version": 1,
        "generator": f"architectworks {__version__}",
        "building": spec.building.model_dump(),
        "space": {"units": "metres", "up": "+Z", "handedness": "right", "datum_level": spec.datum, "datum_elev": spec.levels[spec.datum].model_dump(mode="json")["elev"]},
        "materials": materials,
        "categories": list(CATEGORIES),
        "components": [c.to_json() for c in components],
        "placements": [p.to_json() for p in model.placements],
        "checks": [c.to_json() for c in model.checks],
        "derived": model.derived,
        "points": {k: [round(x, 6) + 0.0, round(y, 6) + 0.0] for k, (x, y) in sorted(model.points.items())},
        "open_items": [o.model_dump(mode="json", exclude_none=True) for o in spec.open_items],
        **({"interior": interior} if interior else {}),
        **({"site": site} if site else {}),
    }


__all__ = ["resolve", "marker_mesh", "MARKER_AT", "MARKER_YAW"]
