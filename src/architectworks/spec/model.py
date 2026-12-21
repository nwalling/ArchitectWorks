"""The Building Spec schema.

A spec is one YAML file per building, written the way the architect set the
building out: levels, control points and types first, placed elements second.
Every value that came off a sheet carries a ``src`` saying where it came from
and on what basis.
"""

from __future__ import annotations

import re

from fractions import Fraction
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer, model_validator

from architectworks.units import format_length, parse_angle, parse_length

Length = Annotated[
    Fraction,
    BeforeValidator(parse_length),
    PlainSerializer(lambda v: format_length(v), return_type=str),
]
Angle = Annotated[float, BeforeValidator(parse_angle), PlainSerializer(lambda v: f"{v:g}deg", return_type=str)]
Basis = Literal["dimensioned", "rule", "measured", "assumed"]
Confidence = Literal["high", "medium", "low"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


class Source(Strict):
    """Where a value came from. ``basis`` orders authority:
    dimensioned > rule > measured > assumed."""

    sheet: str | None = None
    view: str | None = None
    basis: Basis
    confidence: Confidence | None = None
    quote: str | None = Field(None, description="Text as lettered on the sheet")
    note: str | None = None

    @model_validator(mode="after")
    def _default_confidence(self) -> "Source":
        if self.confidence is None:
            self.confidence = {"dimensioned": "high", "rule": "high", "measured": "low", "assumed": "low"}[self.basis]
        return self


class Building(Strict):
    id: str
    code: str = Field(pattern=r"^[A-Z][A-Za-z0-9]{0,11}$", description="Short code used in asset names")
    name: str


class Sheet(Strict):
    title: str
    file: str | None = None
    scale: str | None = None
    calibration: str | None = Field(None, description="pixel positions of named points, for fitting the sheet to the plan")
    note: str | None = None


class Level(Strict):
    elev: Length
    src: Source


class ControlPoint(Strict):
    at: tuple[Length, Length]
    src: Source


class TextureRef(Strict):
    """A texture set (colour, normal, roughness): photographic, from Poly
    Haven, which publishes its assets CC0; or made here (architectworks.texgen)
    for a surface no photo library has."""

    polyhaven: str | None = Field(None, pattern=r"^[a-z0-9_]+$", description="asset id on polyhaven.com")
    generated: Literal["big_sur_river_rock", "big_sur_living_roof", "hex_tile_charcoal"] | None = Field(None, description="a set made by `aw assets` instead of downloaded")
    tile: Length | None = Field(None, description="real-world width of one repeat; default: the asset's own")
    resolution: Literal["1k", "2k", "4k"] = "2k"
    tint: float = Field(0.0, ge=0.0, le=1.0, description="how far to pull the texture's hue toward the material colour")
    value: float = Field(1.0, gt=0.0, le=2.0, description="brightness multiplier on the texture's colour")
    grain: Literal["u", "v"] | None = Field(None, description="wood: which way the grain runs in the photograph, across (u) or up (v) it; it is then laid along the length of every beam and board")
    macro: bool = Field(False, description="add large-scale variation, for ground that would otherwise show its repeat")
    relief: Length | None = Field(None, description="depth of the surface relief, drawn from the set's displacement map as bump (e.g. rubble joints)")

    @model_validator(mode="after")
    def _one_source(self) -> "TextureRef":
        if (self.polyhaven is None) == (self.generated is None):
            raise ValueError("a texture is either polyhaven: <id> or generated: <id>")
        return self

    @property
    def asset(self) -> str:
        return self.polyhaven or self.generated


class Material(Strict):
    unreal: str = Field(pattern=r"^M_[A-Za-z0-9_]+$")
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    translucent: bool = False
    opacity: float = 1.0
    pattern: Literal["rubble", "shingles"] | None = Field(None, description="procedural surface for previews (Blender), used when no texture is fetched")
    texture: TextureRef | None = None
    metallic: float = Field(0.0, ge=0.0, le=1.0)
    roughness: float | None = Field(None, ge=0.0, le=1.0, description="surface roughness where no texture gives it")
    transmission: float = Field(0.0, ge=0.0, le=1.0, description="1 for clear glass: light passes through and refracts, instead of fading by opacity")
    ior: float = Field(1.5, ge=1.0, le=3.0)
    glow: float = Field(0.0, ge=0.0, description="light the surface gives off, in its own colour (Blender's emission strength): a lamp's shade or bulb")


class Profile(Strict):
    """A closed 2D outline in the component's local plan frame (inches)."""

    points: list[tuple[Length, Length]] = Field(min_length=3)
    axis_note: str | None = None
    src: Source


ComponentKind = Literal["column", "beam", "panel", "slab", "wall", "roof", "ring", "dome", "plate", "flue"]


class ComponentType(Strict):
    kind: ComponentKind
    material: str
    profile: str | None = None
    height: Length | None = None
    section: tuple[Length, Length] | None = Field(None, description="width, depth")
    thickness: Length | None = None
    facing: Length | None = Field(None, description="walls: masonry facing outside the dimensioned face")
    lining: str | None = Field(None, description="material of the inside face: a wall's room side (plaster), a roof's underside (the ceiling), a slab's top (the floor finish)")
    rise: Length | None = None
    diameter: Length | None = Field(None, description="flues: pipe diameter")
    cap_diameter: Length | None = Field(None, description="flues: diameter of the ball cap")
    head: Literal["ball", "turbine"] = Field("ball", description="flues: a plain ball cap, or a turbine ventilator whose vanes turn in the wind")
    head_material: str | None = Field(None, description="flues: material of the cap, when not the pipe's")
    collision: bool = True
    src: Source

    def wall_radii(self, r_face: float, to_m) -> tuple[float, float, float]:
        """(inside, outside, bearing centreline) radii in metres for a curved
        wall whose dimensioned face is at ``r_face`` metres: the wall's
        thickness runs inward from that face, any facing outward."""
        t = to_m(self.thickness)
        f = to_m(self.facing) if self.facing is not None else 0.0
        return r_face - t, r_face + f, r_face - t / 2

    @model_validator(mode="after")
    def _fields_for_kind(self) -> "ComponentType":
        need = {
            "column": ("profile", "height"),
            "beam": ("section",),
            "panel": ("thickness",),
            "slab": ("thickness",),
            "wall": ("thickness",),
            "roof": ("thickness",),
            "ring": ("section",),
            "dome": ("rise",),
            "plate": ("section",),
            "flue": ("diameter", "cap_diameter"),
        }[self.kind]
        missing = [f for f in need if getattr(self, f) is None]
        if missing:
            raise ValueError(f"a {self.kind} type needs {', '.join(missing)}")
        return self


class Types(Strict):
    materials: dict[str, Material]
    profiles: dict[str, Profile] = {}
    components: dict[str, ComponentType]


# ---- radial pavilion pattern ------------------------------------------------


class PlanPolygon(Strict):
    sides: int = Field(ge=3, le=12)
    side: Length
    rotation: Angle = Field(description="angle of vertex 0, counter-clockwise from plan +X")
    src: Source


class TypeRef(Strict):
    type: str
    src: Source | None = None


class HeaderSpec(TypeRef):
    top: str = Field(description="level id of the top of header")
    blocking: str | None = Field(None, description="beam type of the continuous blocking that fills from the top of header up to the glass roof")


class DoorSpec(TypeRef):
    """The glazing in each bay: ``type`` is the glass, ``frame`` the frame
    members (face width and depth); two panels make a sliding pair on two
    tracks, one is a fixed pane."""

    frame: str | None = None
    panels: Literal[1, 2] = 1


class GlazedReturnSpec(TypeRef):
    """Fixed glass closing the slot between a glazed run's end column and a
    stone arc that ends just beyond it: a pane on the column's radial line
    from the column out to the wall's inside face, its head under the roof's
    barge beam, held where it meets the masonry by a bracket of ``frame``."""

    ends: list[Literal["start", "end"]] = Field(min_length=1)
    frame: str | None = Field(None, description="beam type of the bracket at the wall and the sill at the floor")


class StoneArcSpec(TypeRef):
    """A masonry arc about the pavilion's center point. Angles are plan
    angles, counter-clockwise from +X; the arc runs from ``start`` to ``end``."""

    radius_outside: Length
    start: Angle
    end: Angle
    top: str = Field(description="level id of the top of masonry")
    returns: bool = Field(False, description="add straight returns from the arc ends to the nearest columns")
    glazed_returns: GlazedReturnSpec | None = Field(None, description="fixed glass from an end column out to the arc, where the arc ends beyond the column")
    segments_per_90: int = Field(24, ge=4)


class SlabSpec(TypeRef):
    edge_offset: Length = Field(description="slab edge beyond the glazing line")


class GlazedRoofSpec(Strict):
    panel: str
    pitch: Angle
    src: Source


class EndWallSpec(TypeRef):
    """What closes the opening under a cone's cut edge, where its span stops
    short of the glass."""

    base: str = Field(description="level id the wall stands on outside the plan (the underside of the flat roofs it rises from)")


class ConicalRoofSpec(Strict):
    type: str
    eave_overhang: Length
    span: Literal["rest", "arcs"] = Field("rest", description="cover every non-glazed angle, or only the stone arcs")
    max_step: Angle = Field(7.5, description="largest angle between roof sections")
    nominal_pitch: Angle | None = Field(None, description="pitch stated in a general note, for cross-checking")
    down_to: str | None = Field(None, description="level id: where the roof's edge runs along the plan's sides rather than over a stone arc, it carries on down past them until its top reaches this level, to sit flush on the flat roofs round the pavilion")
    end_wall: EndWallSpec | None = Field(None, description="with span: arcs, a wall (a panel type) under each cut edge of the cone, from the lantern or the flat roofs up to the roof")
    barge: TypeRef | None = Field(None, description="a beam type capping each cut edge of the cone, from the ring down to the eave or onto the flat roofs, its top flush with the roofing; at the ends of a glazed run it stands in for the hip rafter")
    src: Source


class SillSpec(TypeRef):
    pass


class RingSpec(TypeRef):
    top: str | None = Field(None, description="level id of the top of the compression ring")
    curb: Length = Field(Fraction(0), description="how far the ring's band stands above the roofing, as the skylight's curb")
    radius: Length | None = Field(None, description="outside radius, when it is given rather than derived")
    measured_radius: Length | None = Field(None, description="radius scaled off a sheet, for cross-checking")
    measured_src: Source | None = None

    @model_validator(mode="after")
    def _one_of(self) -> "RingSpec":
        if self.top is None and self.radius is None:
            raise ValueError("a ring needs its top level, its radius, or both")
        return self


class RafterSpec(TypeRef):
    cone_spacing: Angle
    glazed_midspan: bool = True


class EaveSpec(Strict):
    """Trim that closes the conical roof's edges: a fascia over the rafter
    tails at the eave, and a frieze from the top of the stone wall up to the
    underside of the roof."""

    fascia: str = Field(description="a beam type: thickness and depth of the fascia board")
    frieze: str | None = Field(None, description="a beam type for the frieze above the stone arcs")
    src: Source


class LanternSpec(Strict):
    """A raised glass lantern on the pavilion's own hexagon: posts and fixed
    glass from the header up to a second header, and glass facets from there
    to the compression ring."""

    top: str = Field(description="level id of the top of the lantern's header")
    sides: list[int] = Field(min_length=1)
    panel: str = Field(description="panel type for the fixed glass")
    roof_panel: str = Field(description="panel type for the glass facets")
    header: str = Field(description="beam type of the lantern's header")
    skip_headers: list[int] = Field([], description="sides whose header is a longer member modelled on its own")
    post: str = Field(description="beam type of the posts, section across")
    src: Source


class TrellisSpec(Strict):
    """Redwood trellis outside the glazed sides: a pair of brackets along the
    rafter at every glazed column, slats across them parallel to each side."""

    bracket: str = Field(description="beam type of each of the two brackets")
    reach: Length = Field(description="from the column's centre point to the outside of the bracket")
    slat: str = Field(description="beam type of the slats")
    spacing: Length
    src: Source


class RoofSpec(Strict):
    glazed: GlazedRoofSpec | None = None
    conical: ConicalRoofSpec
    sill: SillSpec
    rafters: RafterSpec
    ring: RingSpec
    skylight: TypeRef | None = None
    eave: EaveSpec | None = None
    lantern: LanternSpec | None = None


def contiguous_run(sides: list[int], n: int) -> tuple[int, int]:
    """(first side, count) of a run of polygon sides that may wrap past n-1."""
    if not sides:
        return 0, 0
    s = sorted(set(sides))
    if len(s) == n:
        return 0, n
    for start in s:
        run = [(start + i) % n for i in range(len(s))]
        if sorted(run) == s:
            return start, len(s)
    raise ValueError(f"glazed sides {sides} are not one contiguous run")


class RadialPavilion(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    pattern: Literal["radial_pavilion"]
    name: str | None = None
    center: str
    floor: str
    plan: PlanPolygon
    glazed_sides: list[int] = []
    columns: TypeRef
    header: HeaderSpec
    doors: DoorSpec
    stone_arcs: list[StoneArcSpec] = []
    slab: SlabSpec
    roof: RoofSpec | None = None
    trellis: TrellisSpec | None = None

    @model_validator(mode="after")
    def _sides(self) -> "RadialPavilion":
        n = self.plan.sides
        bad = [s for s in self.glazed_sides if not 0 <= s < n]
        if bad:
            raise ValueError(f"glazed_sides {bad} outside 0..{n - 1}")
        contiguous_run(self.glazed_sides, n)
        if self.roof and self.roof.glazed and not self.glazed_sides:
            raise ValueError("a glazed roof needs glazed sides")
        return self


class StoneRing(Strict):
    """A free-standing masonry arc or ring: a stair tower, a hearth, a curved
    room wall that belongs to no hexagon."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    pattern: Literal["stone_ring"]
    name: str | None = None
    center: str
    floor: str
    type: str
    radius_outside: Length
    start: Angle = 0.0
    end: Angle = 360.0
    top: str
    footprint: Literal["none", "sector", "circle"] = Field("sector", description="what this element adds to its floor slab")
    slab: TypeRef | None = None
    segments_per_90: int = Field(24, ge=4)
    src: Source


class RoundMass(Strict):
    """A solid cylinder of masonry: a flue or a round core."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    pattern: Literal["round_mass"]
    name: str | None = None
    center: str
    floor: str
    type: str
    radius: Length
    top: str
    src: Source


class Link(Strict):
    """A straight glazed or masonry wall between two named points, such as
    ``pav_tl.v0`` (a pavilion vertex), ``pav_tl.arc0.start`` (an arc end) or a
    control point id."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    pattern: Literal["link"]
    kind: Literal["glazed", "masonry"]
    start: str
    end: str
    floor: str
    type: str = Field(description="door panel type for glazed links, wall type for masonry")
    header: HeaderSpec | None = None
    top: str | None = Field(None, description="level id of the top of a masonry link")
    inset: Length = Fraction(6)
    lettered: Length | None = Field(None, description="length written on the sheet, for cross-checking")
    frame: str | None = Field(None, description="glazed links: beam type of the frame round the glass")
    panels: Literal[1, 2] = 1
    src: Source


PointRef = str | tuple[Length, Length]


class OutlineCircle(Strict):
    center: str = Field(description="named point")
    radius: Length


# Big Sur natives modelled here (architectworks.natives, blendgen/nativeplants.py)
NativePlant = Literal["dudleya_farinosa", "dudleya_caespitosa", "hesperoyucca_whipplei", "sedum_spathulifolium", "eriogonum_latifolium"]


class RoofPlant(Strict):
    """Plants set into a living roof's mat, in drifts."""

    polyhaven: str | None = Field(None, pattern=r"^[a-z0-9_]+$", description="model id on polyhaven.com")
    native: NativePlant | None = Field(None, description="a Big Sur native modelled here")
    per_m2: float = Field(gt=0, description="plants per square metre of plantable roof")
    scale: tuple[float, float] = (0.8, 1.2)
    spacing: Length = Field(Fraction(0), description="least distance between two plants on the roof, of any kind, when this one is placed")
    drift: Length = Field(Fraction(0), description="plants come in drifts about this far across; 0 scatters them evenly")
    note: str | None = None

    @model_validator(mode="after")
    def _one_model(self):
        if (self.polyhaven is None) == (self.native is None):
            raise ValueError("a roof plant is either polyhaven: <id> or native: <id>")
        return self

    @property
    def model(self) -> str:
        return self.polyhaven or self.native


class LivingRoof(Strict):
    """A green roof: the roof type's material is the planted mat (moss and
    stonecrop over a thin growing medium); these plants stand in it. They
    keep ``margin`` clear of the roof's edges, of anything standing through
    it, and ``eave`` clear of a higher roof's eave."""

    plants: list[RoofPlant] = []
    margin: Length = Field(Fraction(6), description="clear of the roof's edges, flue flashings and skylight curbs")
    eave: Length = Field(Fraction(10), description="clear of where a higher roof comes down onto this one")
    seed: int = 1
    src: Source


class FlatRoofSkylight(TypeRef):
    """A glass skylight standing on a flat roof. A gable has glass on both
    slopes and triangular ends; a shed has one slope, a back and two
    right-triangle ends, rising to the left of ``axis``. A ridge beam runs
    along the top and past the ends, its tips turned up by ``beam_lift``."""

    form: Literal["gable", "shed"] = "gable"
    center: tuple[Length, Length] = Field(description="plan centre of the skylight's footprint")
    length: Length = Field(description="along the ridge")
    width: Length = Field(description="across the ridge in plan: eave to eave (gable), low edge to high edge (shed)")
    rise: Length
    axis: Angle = Field(description="plan direction of the ridge, counter-clockwise from +X")
    frame: str = Field(description="type of the ends, back and ridge beam")
    beam_overhang: Length = Field(Fraction(0), description="how far the ridge beam runs past each end")
    beam_lift: Length = Field(Fraction(0), description="how far the ridge beam's tips turn up")


class FlatRoof(Strict):
    """A flat roof over an outline traced on the roof plan. Where another
    roof rises above it, it is cut back to meet that roof."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    pattern: Literal["flat_roof"]
    name: str | None = None
    floor: str = Field(description="level of the floor it covers")
    type: str = Field(description="a roof type: thickness and material")
    top: str = Field(description="level id of the top of the roof")
    outline: list[PointRef] = Field(min_length=3, description="named points or plan coordinates, in order")
    circles: list[OutlineCircle] = Field([], description="round pieces added to the outline")
    trim: bool = Field(True, description="cut away wherever another roof is above this one")
    skylights: list[FlatRoofSkylight] = []
    fascia: str | None = Field(None, description="a beam type run round the drawn edge (not where it is cut back), standing 1\" proud of the roof as a gravel stop")
    living: LivingRoof | None = Field(None, description="a green roof: plants set into the roof's planted mat")
    src: Source


class Member(Strict):
    """A straight beam between two plan points, its top at a level."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    pattern: Literal["member"]
    name: str | None = None
    floor: str
    start: PointRef
    end: PointRef
    top: str = Field(description="level id of the top of the member")
    type: str = Field(description="a beam type")
    src: Source


class Flue(Strict):
    """A round flue pipe rising from a masonry mass to a ball cap."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    pattern: Literal["flue"]
    name: str | None = None
    center: str
    floor: str
    type: str = Field(description="a flue type: pipe and cap diameters")
    base: str = Field(description="level id where the pipe starts")
    top: str = Field(description="level id of the top of the cap")
    src: Source


class Deck(Strict):
    """Low decking outside glazed walls, its top at the floor. Each run is a
    chain of points along the glazing line; the deck lies on the side of the
    chain away from the floor slab. Boards run parallel to each stretch of
    wall, laid from the outer edge in, and meet the next stretch's boards on
    the mitre; the last board is ripped to meet the slab. A rim board runs
    under the outer edge and down into the ground."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    pattern: Literal["deck"]
    name: str | None = None
    floor: str = Field(description="level id: the top of the boards")
    type: str = Field(description="a beam type: the board's width and thickness")
    gap: Length = Field(Fraction(1, 4), description="between boards")
    width: Length = Field(description="out from the glazing line to the deck's outer edge")
    rim: str | None = Field(None, description="beam type of the rim board under the outer edge: thickness and depth")
    runs: list[list[PointRef]] = Field(min_length=1, description="chains of named points or plan coordinates along the glazing line")
    radial_ends: list[str] = Field([], description="run ends at these pavilion vertices (pav.vK) are cut on the pavilion's radial line through the vertex, the corner's mitre, rather than square, so the deck runs on past the column out to the wall beyond it")
    src: Source

    @model_validator(mode="after")
    def _runs(self) -> "Deck":
        for run in self.runs:
            if len(run) < 2:
                raise ValueError(f"deck {self.id}: a run needs two or more points")
        ends = {r for run in self.runs for r in (run[0], run[-1]) if isinstance(r, str)}
        for name in self.radial_ends:
            if name not in ends or not re.fullmatch(r"[a-z][a-z0-9_]*\.v\d+", name):
                raise ValueError(f"deck {self.id}: radial end {name!r} is not a pavilion vertex at the end of a run")
        return self


Element = Annotated[RadialPavilion | StoneRing | RoundMass | Link | FlatRoof | Flue | Member | Deck, Field(discriminator="pattern")]


# ---- checks and open items --------------------------------------------------


class Chain(Strict):
    """A dimension string: its parts must sum to its overall."""

    sheet: str
    where: str
    parts: list[Length] = Field(min_length=2)
    overall: Length
    tolerance: Length = Fraction(1, 16)
    note: str | None = None


class RuleCheck(Strict):
    rule: Literal["hexagon_apothem", "hexagon_half_side"]
    side: Length
    dimensioned: Length
    sheet: str
    tolerance: Length = Fraction(1, 4)


class Checks(Strict):
    chains: list[Chain] = []
    rules: list[RuleCheck] = []


class OpenItem(Strict):
    kind: Literal["unresolved_reference", "missing_sheet", "assumption", "conflict", "simplification"]
    ref: str | None = None
    cited_by: list[str] = []
    what: str | None = None
    effect: str


class FloorPatch(Strict):
    """Floor where no element's footprint reaches: the resolver lays only
    what no slab or deck already covers inside ``outline``."""

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    level: str
    type: str = Field(description="slab type")
    outline: list[PointRef] = Field(min_length=3)
    src: Source


class FloorStep(Strict):
    """A solid step standing on ``level``, ``up`` high at its top."""

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    level: str
    up: Length
    type: str = Field(description="slab type: its material, and its lining as the tread")
    outline: list[PointRef] = Field(min_length=3)
    src: Source


class Floors(Strict):
    gap_fill: Length = Field(Fraction(0), description="close gaps narrower than twice this between footprints on one level, where a flat roof covers them")
    patches: list[FloorPatch] = []
    steps: list[FloorStep] = []


class InteriorPiece(Strict):
    """A kind of furniture: one of the forms drawn in architectworks.geom.pieces,
    to a size, each of its parts finished in a material."""

    form: str
    size: tuple[Length, Length, Length] | None = Field(None, description="width, depth, height; default: the form's usual size")
    finish: dict[str, str] = Field(default_factory=dict, description="part of the form -> material id, over interior.finish")
    bend: Length | None = Field(None, description="sofas, benches, bookcases, rugs: curved so that the back follows a wall of this radius; the piece's origin becomes the wall's centre")
    drop: Length | None = Field(None, description="pendants: length of cord above the lamp")
    bar: Length | None = Field(None, description="pendants: length of the rod the cord hangs from")
    seats: int | None = Field(None, ge=1, le=8)
    seed: int | None = None
    shape: Literal["rect", "round", "pebble"] | None = Field(None, description="rugs")
    note: str | None = None

    def options(self, to_m) -> dict[str, Any]:
        out: dict[str, Any] = {k: to_m(getattr(self, k)) for k in ("bend", "drop", "bar") if getattr(self, k) is not None}
        out.update({k: getattr(self, k) for k in ("seats", "seed", "shape") if getattr(self, k) is not None})
        return out


class InteriorItem(Strict):
    piece: str
    id: str | None = Field(None, pattern=r"^[a-z0-9_]+$", description="only needed where something else stands on it")
    at: tuple[Length, Length] = Field((Fraction(0), Fraction(0)), description="plan offset from the room's centre (from the middle of the piece it stands on)")
    turn: Angle = Field(0.0, description="counter-clockwise; at 0 a piece faces plan +Y")
    up: Length = Field(Fraction(0), description="height above the floor, or above what it stands on")
    atop: str | None = Field(None, description="id of the item in this room it stands on")


class InteriorPlant(Strict):
    polyhaven: str | None = Field(None, pattern=r"^[a-z0-9_]+$")
    native: NativePlant | None = None
    at: tuple[Length, Length] = (Fraction(0), Fraction(0))
    pot: str | None = Field(None, description="id of the pot in this room it grows in")
    scale: float = Field(1.0, gt=0)
    turn: Angle = 0.0
    variant: int = Field(0, ge=0, description="which of the model's plants, counted from 0")

    @model_validator(mode="after")
    def _one_model(self):
        if (self.polyhaven is None) == (self.native is None):
            raise ValueError("a plant is either polyhaven: <id> or native: <id>")
        return self

    @property
    def model(self) -> str:
        return self.polyhaven or self.native


class InteriorLamp(Strict):
    """A lit lamp's light, as a small warm sphere."""

    at: tuple[Length, Length] = (Fraction(0), Fraction(0))
    lamp: str | None = Field(None, description="id of the lamp in this room it belongs to")
    up: Length = Field(description="height above the floor, or above the foot of the lamp it is in")
    watts: float = Field(gt=0, description="radiant power, as Blender counts it")
    kelvin: float = Field(2700.0, ge=1500, le=8000)
    radius: Length = Field(Fraction(2))


class InteriorRoom(Strict):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    center: str = Field(description="control or named point the offsets are from")
    level: str
    items: list[InteriorItem] = []
    plants: list[InteriorPlant] = []
    lamps: list[InteriorLamp] = []
    note: str | None = None


class InteriorView(Strict):
    """Where to stand indoors: a camera for the renders and a standpoint in
    the web explorer."""

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    label: str
    room: str
    eye: tuple[Length, Length]
    height: Length = Field(Fraction(60), description="of the lens above the room's floor")
    target: tuple[Length, Length]
    target_height: Length = Fraction(40)
    lens: float = Field(20.0, gt=5, lt=200, description="focal length on a 36 mm wide sensor")
    exposure: float | None = Field(None, description="stops, over interior.exposure")


class Interior(Strict):
    """Furniture, lamps and indoor plants: a decorating scheme, not part of
    the drawings unless ``src`` says so."""

    finish: dict[str, str] = Field(default_factory=dict, description="part (wood, cloth, metal, ...) -> material id")
    pieces: dict[str, InteriorPiece]
    rooms: list[InteriorRoom]
    views: list[InteriorView] = []
    exposure: float = Field(0.0, description="stops, for the indoor renders")
    src: Source


class SiteLocation(Strict):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    utc_offset: float = Field(description="hours, for the sun's position")
    note: str | None = None


class SiteBeds(Strict):
    """Garden beds round the building, mulched with gravel: the ground in
    them is ``ground`` (a gravel texture) in place of the photographs', the
    garden plantings grow only in them, and nothing wild does."""

    out: Length = Field(description="how far out from the building the beds reach; their edge wanders a metre or two, and on a site with a bare pad (terrain.bare) they keep to it")
    ground: str = Field(description="material id of the gravel")


class SiteTerrain(Strict):
    """Ground beyond the graded pad. Either invented (smooth rolling relief
    plus a steady fall, and far hills on the horizon) or, with ``source:
    usgs``, the real ground round ``location``: USGS 3DEP elevation and the
    NAIP aerial photographs, which also colour the ground and say where
    trees, scrub and grass grow."""

    source: Literal["invented", "usgs"] = "invented"
    pad: Length = Field(description="graded ground at finished grade, measured out from the building")
    blend: Length = Field(description="distance over which the pad eases into the terrain")
    extent: Length = Field(description="half-width of the detailed terrain")
    mow: Length = Field(Fraction(0), description="usgs: within about this of the building the ground is grass, whatever the photographs show (defensible space, kept mown); the edge wanders a few metres")
    clear: Length = Field(Fraction(0), description="usgs: within this of the building, the aerial photographs (and the cover read from them) are replaced by a matching patch of the site from nearby, for a pin that lands on existing buildings, drives or a pool")
    bare: list[PointRef] = Field(default_factory=list, description="usgs: outline (plan points, in order) of bare graded earth where nothing grows: a building pad, a yard; its edge wanders a little")
    beds: SiteBeds | None = Field(None, description="usgs: gravel garden beds round the building, where the garden plantings grow")
    relief: Length = Field(Fraction(0), description="invented: height of the rolling ground")
    wavelength: Length = Field(Fraction(100), description="invented: typical distance between rises")
    fall: Angle = Field(0.0, description="invented: plan direction the ground falls toward, counter-clockwise from plan +X")
    grade: float = Field(0.0, description="invented: general slope, rise over run")
    hills: Length = Field(Fraction(0), description="invented: height of the far hills")
    seed: int = 1
    ground: str = Field(description="material id of the ground")


class SitePlanting(Strict):
    polyhaven: str | None = Field(None, pattern=r"^[a-z0-9_]+$", description="model id on polyhaven.com")
    native: NativePlant | None = Field(None, description="a Big Sur native modelled here (`aw assets` makes it), in place of a Poly Haven model")
    count: int = Field(ge=0)
    near: Length = Field(description="nearest to the building")
    far: Length = Field(description="farthest from the building")
    scale: tuple[float, float] = (0.8, 1.2)
    spacing: Length = Field(Fraction(0), description="least distance between two of these")
    controls: dict[str, float] = Field(default_factory=dict, description="values for the model's own material controls, by input name (Poly Haven's grasses have 'Dead Amount', 0 green to 1 straw)")
    cover: Literal["any", "canopy", "scrub", "grass", "bare"] = Field("any", description="with real terrain: only where the aerial photograph shows this cover")
    bearing: tuple[Angle, Angle] | None = Field(None, description="only within this compass sector as seen from the middle of the building: clockwise from the first bearing to the second")
    clear_views: bool = Field(True, description="spaced plants keep out of the site cameras' lines of sight to the building; false for a stand a photograph shows standing in one (then only the camera's own spot is kept clear). Plants lower than about knee height never block a view and are not kept out")
    garden: bool = Field(False, description="planted beds: may grow on the bare pad (terrain.bare), which nothing wild does; with terrain.beds, grows only in the beds")
    drift: Length = Field(Fraction(0), description="plants come in drifts about this far across, with open ground between, as a garden or a bluff plants them; 0 scatters them evenly")
    note: str | None = None

    @model_validator(mode="after")
    def _one_model(self):
        if (self.polyhaven is None) == (self.native is None):
            raise ValueError("a planting is either polyhaven: <id> or native: <id>")
        return self

    @property
    def model(self) -> str:
        return self.polyhaven or self.native


class SiteSun(Strict):
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    time: str = Field(pattern=r"^\d{2}:\d{2}$", description="local clock time")


class SiteSky(Strict):
    """A photographed sky (an HDRI from Poly Haven, CC0) for lighting and
    background. It is turned so its sun stands on the sun's computed
    bearing; its own sun height is reported against the computed one."""

    hdri: str = Field(pattern=r"^[a-z0-9_]+$", description="HDRI id on polyhaven.com; 'puresky' ones have no ground in them")
    resolution: Literal["1k", "2k", "4k", "8k"] = "4k"
    exposure: float = Field(0.0, description="stops, applied in the render")
    visibility_km: float = Field(26.0, gt=0, description="how far a dark hill can be seen before the air hides it (meteorological range); distant ground fades toward the horizon accordingly")


class SitePhoto(Strict):
    """A photograph of the site and the camera that took it: where it stood
    and which way it looked. Heading, tilt and angle of view are best fitted
    to the skyline against the elevation data, which is far enough away not
    to care where on the pad the photographer stood; the spot comes from
    what stands nearer. The build renders the same view beside it."""

    name: str = Field(pattern=r"^[a-z0-9-]+$", description="names the camera and the files")
    file: str = Field(description="the photograph, relative to the spec")
    at: PointRef = Field(description="plan point the photograph was taken from")
    eye: Length = Field(Fraction(63), description="height of the lens above the ground")
    heading: Angle = Field(description="compass bearing of the middle of the picture, clockwise from true north")
    pitch: Angle = Field(0.0, description="tilt above level")
    roll: Angle = Field(0.0, description="turn of the picture about the line of sight, counter-clockwise as the photographer sees it")
    fov: Angle = Field(description="angle of view across the picture's width")
    note: str | None = None
    src: Source


class Site(Strict):
    """Where the building stands and what is round it. Without a site plan
    almost all of it is assumed, and says so."""

    location: SiteLocation
    true_north: Angle = Field(description="plan direction of true north, counter-clockwise from plan +X")
    grade: str = Field(description="level id of finished grade at the building")
    terrain: SiteTerrain
    planting: list[SitePlanting] = []
    sun: SiteSun
    sky: SiteSky | None = None
    photos: list[SitePhoto] = []
    src: Source


class BuildingSpec(Strict):
    spec_version: str
    building: Building
    units: Literal["imperial", "metric"]
    datum: str = Field(description="level id that becomes z = 0 in Blender and Unreal")
    sheets: dict[str, Sheet]
    levels: dict[str, Level]
    control: dict[str, ControlPoint]
    types: Types
    elements: list[Element]
    floors: Floors = Floors()
    interior: Interior | None = None
    site: Site | None = None
    checks: Checks = Checks()
    open_items: list[OpenItem] = []

    @model_validator(mode="after")
    def _references(self) -> "BuildingSpec":
        errors: list[str] = []
        if self.datum not in self.levels:
            errors.append(f"datum: unknown level {self.datum!r}")
        comps, mats, profs = self.types.components, self.types.materials, self.types.profiles

        def src_ok(src: Source | None, where: str) -> None:
            if src and src.sheet and src.sheet not in self.sheets:
                errors.append(f"{where}: unknown sheet {src.sheet!r}")

        def level_ok(lvl: str | None, where: str) -> None:
            if lvl is not None and lvl not in self.levels:
                errors.append(f"{where}: unknown level {lvl!r}")

        def type_ok(ref: str | None, kind: str, where: str) -> None:
            if ref is None:
                return
            if ref not in comps:
                errors.append(f"{where}: unknown type {ref!r}")
            elif comps[ref].kind != kind:
                errors.append(f"{where}: type {ref!r} is a {comps[ref].kind}, expected a {kind}")

        for name, c in comps.items():
            if c.material not in mats:
                errors.append(f"types.components.{name}: unknown material {c.material!r}")
            if c.head_material is not None and c.head_material not in mats:
                errors.append(f"types.components.{name}: unknown head material {c.head_material!r}")
            if c.lining is not None and c.lining not in mats:
                errors.append(f"types.components.{name}: unknown lining material {c.lining!r}")
            if c.profile and c.profile not in profs:
                errors.append(f"types.components.{name}: unknown profile {c.profile!r}")
            src_ok(c.src, f"types.components.{name}")
        for name, lv in self.levels.items():
            src_ok(lv.src, f"levels.{name}")
        ids = [el.id for el in self.elements]
        for dup in sorted({i for i in ids if ids.count(i) > 1}):
            errors.append(f"elements: id {dup!r} used twice")
        for el in self.elements:
            w = f"elements.{el.id}"
            level_ok(el.floor, w)
            if isinstance(el, Link):
                type_ok(el.type, "panel" if el.kind == "glazed" else "wall", w)
                if el.header:
                    type_ok(el.header.type, "beam", w)
                    level_ok(el.header.top, w)
                type_ok(el.frame, "beam", w)
                level_ok(el.top, w)
                if el.kind == "masonry" and el.top is None:
                    errors.append(f"{w}: a masonry link needs a top level")
                continue
            if isinstance(el, Member):
                type_ok(el.type, "beam", w)
                level_ok(el.top, w)
                continue
            if isinstance(el, Deck):
                type_ok(el.type, "beam", w)
                type_ok(el.rim, "beam", w)
                continue
            if isinstance(el, FlatRoof):
                type_ok(el.type, "roof", w)
                level_ok(el.top, w)
                for sk in el.skylights:
                    type_ok(sk.type, "panel", w)
                    type_ok(sk.frame, "beam", w)
                if el.living is not None:
                    src_ok(el.living.src, f"{w}.living")
                continue
            if el.center not in self.control:
                errors.append(f"{w}: unknown control point {el.center!r}")
            if isinstance(el, Flue):
                type_ok(el.type, "flue", w)
                level_ok(el.base, w)
                level_ok(el.top, w)
                continue
            if isinstance(el, StoneRing):
                type_ok(el.type, "wall", w)
                level_ok(el.top, w)
                if el.slab:
                    type_ok(el.slab.type, "slab", w)
                continue
            if isinstance(el, RoundMass):
                type_ok(el.type, "wall", w)
                level_ok(el.top, w)
                continue
            level_ok(el.header.top, w)
            type_ok(el.columns.type, "column", w)
            type_ok(el.header.type, "beam", w)
            type_ok(el.doors.type, "panel", w)
            type_ok(el.doors.frame, "beam", w)
            type_ok(el.header.blocking, "beam", w)
            type_ok(el.slab.type, "slab", w)
            for a in el.stone_arcs:
                type_ok(a.type, "wall", w)
                level_ok(a.top, w)
            if el.roof:
                r = el.roof
                level_ok(r.ring.top, w)
                type_ok(r.glazed.panel if r.glazed else None, "panel", w)
                type_ok(r.conical.type, "roof", w)
                if r.conical.down_to:
                    level_ok(r.conical.down_to, w)
                if r.conical.end_wall:
                    type_ok(r.conical.end_wall.type, "panel", w)
                    level_ok(r.conical.end_wall.base, w)
                type_ok(r.sill.type, "beam", w)
                type_ok(r.rafters.type, "beam", w)
                type_ok(r.ring.type, "ring", w)
                type_ok(r.skylight.type if r.skylight else None, "dome", w)
                if r.eave:
                    type_ok(r.eave.fascia, "beam", w)
                    type_ok(r.eave.frieze, "beam", w)
                if r.lantern:
                    level_ok(r.lantern.top, w)
                    type_ok(r.lantern.panel, "panel", w)
                    type_ok(r.lantern.roof_panel, "panel", w)
                    type_ok(r.lantern.header, "beam", w)
                    type_ok(r.lantern.post, "beam", w)
            if el.trellis:
                type_ok(el.trellis.bracket, "beam", w)
                type_ok(el.trellis.slat, "beam", w)
                if not r.glazed and (r.ring.top is None or r.ring.radius is None) and not el.stone_arcs:
                    errors.append(f"{w}: without a glazed roof the ring needs both its top and its radius, or a stone arc to bear on")
        if self.site is not None:
            level_ok(self.site.grade, "site")
            if self.site.terrain.ground not in mats:
                errors.append(f"site.terrain: unknown material {self.site.terrain.ground!r}")
            if self.site.terrain.beds and self.site.terrain.beds.ground not in mats:
                errors.append(f"site.terrain.beds: unknown material {self.site.terrain.beds.ground!r}")
            src_ok(self.site.src, "site")
        for kind, laid in (("patches", self.floors.patches), ("steps", self.floors.steps)):
            for f in laid:
                w = f"floors.{kind}.{f.id}"
                level_ok(f.level, w)
                type_ok(f.type, "slab", w)
                src_ok(f.src, w)
        if self.interior is not None:
            errors += self._interior_errors(self.interior, mats)
            src_ok(self.interior.src, "interior")
            for room in self.interior.rooms:
                level_ok(room.level, f"interior.rooms.{room.id}")
        for ch in self.checks.chains:
            if ch.sheet not in self.sheets:
                errors.append(f"checks.chains: unknown sheet {ch.sheet!r}")
        if errors:
            raise ValueError("; ".join(errors))
        return self


    def _interior_errors(self, interior: Interior, mats: dict[str, Material]) -> list[str]:
        from architectworks.geom.pieces import PIECES

        errors = []
        for pid, piece in interior.pieces.items():
            w = f"interior.pieces.{pid}"
            if piece.form not in PIECES:
                errors.append(f"{w}: unknown form {piece.form!r}")
                continue
            parts = PIECES[piece.form][1]
            for part in piece.finish:
                if part not in parts:
                    errors.append(f"{w}: a {piece.form} has no part {part!r} (it has {', '.join(parts)})")
            for part in parts:
                mat = piece.finish.get(part, interior.finish.get(part))
                if mat is None:
                    errors.append(f"{w}: no material for its {part}")
                elif mat not in mats:
                    errors.append(f"{w}: unknown material {mat!r}")
        rooms = [r.id for r in interior.rooms]
        for dup in sorted({r for r in rooms if rooms.count(r) > 1}):
            errors.append(f"interior.rooms: id {dup!r} used twice")
        for room in interior.rooms:
            w = f"interior.rooms.{room.id}"
            seen: set[str] = set()
            for item in room.items:
                if item.piece not in interior.pieces:
                    errors.append(f"{w}: unknown piece {item.piece!r}")
                if item.atop is not None and item.atop not in seen:
                    errors.append(f"{w}: {item.piece!r} stands on {item.atop!r}, which is not an item listed before it")
                if item.id is not None:
                    if item.id in seen:
                        errors.append(f"{w}: item id {item.id!r} used twice")
                    seen.add(item.id)
            for ref in [p.pot for p in room.plants] + [lamp.lamp for lamp in room.lamps]:
                if ref is not None and ref not in seen:
                    errors.append(f"{w}: unknown item {ref!r}")
        for view in interior.views:
            if view.room not in rooms:
                errors.append(f"interior.views.{view.id}: unknown room {view.room!r}")
        return errors


def json_schema() -> dict[str, Any]:
    return BuildingSpec.model_json_schema()
