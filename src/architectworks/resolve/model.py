"""What the resolver produces: components (meshes), placements and checks."""

from __future__ import annotations

import hashlib
import json
import string
from dataclasses import dataclass, field
from typing import Any

from architectworks.geom.mesh import Mesh, bounds, box_uvs, is_closed, is_convex, radial_uvs, volume
from architectworks.geom.xform import Matrix, rounded
from architectworks.spec.model import Source

CATEGORIES = ("Ground", "Structure", "Envelope", "Roof", "Fixtures", "Furnishings")
# not the building: left out of its size, and never cut to fit round it
LOOSE = ("Fixtures", "Furnishings")


def src_dict(src: Source | None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if src is not None:
        out = {k: v for k, v in src.model_dump().items() if v is not None}
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


@dataclass
class Component:
    name: str
    category: str
    mesh: Mesh
    material: str  # Unreal material name, e.g. M_Concrete
    collision: list[Mesh]
    nanite: bool
    source: dict[str, Any]
    uv: str = "box"  # box | cylinder | cone: see geom.mesh.radial_uvs
    lining: str | None = None  # Unreal material of the faces on slot 1 (the inside)
    slots: list[str] | None = None  # furnishings: the Unreal material of every slot

    @property
    def material_slots(self) -> list[str]:
        if self.slots is not None:
            return list(self.slots)
        if self.lining is not None and 1 in (self.mesh.face_mat or []):
            return [self.material, self.lining]
        return [self.material]

    def uvs(self) -> list:
        if self.mesh.uv is not None:
            return self.mesh.uv
        return box_uvs(self.mesh) if self.uv == "box" else radial_uvs(self.mesh, self.uv)

    def to_json(self) -> dict[str, Any]:
        bmin, bmax = bounds(self.mesh)
        return {
            "name": self.name,
            "category": self.category,
            "material_slots": self.material_slots,
            "nanite": self.nanite,
            "mesh": {**self.mesh.to_json(), "uv": [[[round(u, 6) + 0.0, round(v, 6) + 0.0] for u, v in f] for f in self.uvs()], "uv_mode": self.uv},
            "collision": [c.to_json() for c in self.collision],
            "bounds": {"min": [round(c, 6) + 0.0 for c in bmin], "max": [round(c, 6) + 0.0 for c in bmax]},
            "volume_m3": round(volume(self.mesh), 6),
            "triangles": self.mesh.triangle_count,
            "source": self.source,
        }


@dataclass
class Placement:
    id: str
    component: str
    category: str
    matrix: Matrix
    element: str
    basis: str
    confidence: str
    source: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "component": self.component,
            "category": self.category,
            "element": self.element,
            "matrix": rounded(self.matrix),
            "basis": self.basis,
            "confidence": self.confidence,
            "source": self.source,
        }


@dataclass
class Footprint:
    """An element's share of its floor slab, in plan metres (world XY)."""

    element: str
    level: str
    slab_type: str
    polygon: Any  # shapely Polygon
    hulls: list[list[tuple[float, float]]]  # convex outlines for collision
    source: dict[str, Any]


@dataclass
class Check:
    id: str
    kind: str  # chain | rule | derived
    status: str  # pass | conflict | info
    message: str
    values: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "status": self.status, "message": self.message, "values": self.values}


def fingerprint(mesh: Mesh) -> str:
    payload = json.dumps(mesh.to_json(ndigits=5), sort_keys=True).encode()
    return hashlib.sha1(payload).hexdigest()


def variant_letters(i: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA, ... (spreadsheet columns)."""
    out = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        out = string.ascii_uppercase[r] + out
    return out


class Model:
    """Collects components (deduplicated by geometry) and placements."""

    def __init__(self) -> None:
        self.components: dict[str, Component] = {}
        self._variants: dict[str, list[tuple[str, str]]] = {}
        self.placements: list[Placement] = []
        self.checks: list[Check] = []
        self.derived: dict[str, dict[str, Any]] = {}
        self.points: dict[str, tuple[float, float]] = {}
        self.footprints: list[Footprint] = []
        # decked or paved ground outside the footprints (shapely polygons): kept clear of planting, no slab under it
        self.outdoor: list[Any] = []
        # plan areas a flat roof encloses (shapely polygons): the floor may close gaps there
        self.covered: list[Any] = []
        # plants set into living roofs: {roof, model, source, points: [[x, y, z, rot, scale], ...]}
        self.roof_planting: list[dict[str, Any]] = []

    def _validate(self, name: str, mesh: Mesh, collision: list[Mesh]) -> None:
        if not is_closed(mesh):
            raise ValueError(f"{name}: mesh is not closed")
        if volume(mesh) <= 0:
            raise ValueError(f"{name}: mesh has no volume")
        for i, hull in enumerate(collision):
            if not is_convex(hull):
                raise ValueError(f"{name}: collision piece {i} is not convex")

    def shared(self, prefix: str, base: str, category: str, mesh: Mesh, material: str, collision: list[Mesh], nanite: bool, source: dict, uv: str = "box", lining: str | None = None, slots: list[str] | None = None) -> str:
        """Register geometry that many placements may share. Identical
        geometry under the same base name reuses one component; different
        geometry gets the next variant letter (_A, _B, ...)."""
        fp = fingerprint(mesh)
        variants = self._variants.setdefault(base, [])
        for name, existing in variants:
            if existing == fp:
                return name
        name = f"{prefix}_{base}_{variant_letters(len(variants))}"
        self._validate(name, mesh, collision)
        variants.append((name, fp))
        self.components[name] = Component(name, category, mesh, material, collision, nanite, source, uv, lining, slots)
        return name

    def unique(self, name: str, category: str, mesh: Mesh, material: str, collision: list[Mesh], nanite: bool, source: dict, uv: str = "box", lining: str | None = None, slots: list[str] | None = None) -> str:
        if name in self.components:
            raise ValueError(f"component {name} defined twice")
        self._validate(name, mesh, collision)
        self.components[name] = Component(name, category, mesh, material, collision, nanite, source, uv, lining, slots)
        return name

    def place(self, placement: Placement) -> None:
        if placement.component not in self.components:
            raise KeyError(placement.component)
        if any(p.id == placement.id for p in self.placements):
            raise ValueError(f"placement id {placement.id} used twice")
        self.placements.append(placement)
