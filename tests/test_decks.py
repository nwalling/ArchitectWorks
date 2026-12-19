"""Low redwood decks outside the glazed walls: boards at the floor, mitred
where the wall turns, a rim into the ground, and the floor slab cut back to
the glass so no concrete lip shows."""

import numpy as np
import pytest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from architectworks.resolve import resolve
from architectworks.resolve.decks import run_zones
from architectworks.spec import load_spec
from architectworks.spec.model import BuildingSpec
from tests.conftest import ROOT

FT = 0.3048
INCH = 0.0254


@pytest.fixture(scope="module")
def house():
    return resolve(load_spec(ROOT / "projects" / "example-house" / "house.yaml"))


def _world(house, p):
    c = next(c for c in house["components"] if c["name"] == p["component"])
    M = np.array(p["matrix"])
    V = np.array(c["mesh"]["verts"])
    return (M[:3, :3] @ V.T).T + M[:3, 3], c


def _plan(house, pred):
    """Union of the up-facing faces of every placement matching ``pred``, in plan."""
    tris = []
    for p in house["placements"]:
        if not pred(p):
            continue
        V, c = _world(house, p)
        for f in c["mesh"]["faces"]:
            P = V[f]
            n = np.cross(P[1] - P[0], P[2] - P[0])
            if np.linalg.norm(n) > 1e-12 and n[2] / np.linalg.norm(n) > 0.9:
                tris.append(Polygon(P[:, :2]).buffer(0))
    return unary_union(tris)


def _decks(house):
    return [p for p in house["placements"] if ".deck." in p["id"]]


def test_decks_are_at_the_floor_with_a_rim_into_the_ground(house):
    decks = _decks(house)
    boards = [p for p in decks if ".rim." not in p["id"]]
    rims = [p for p in decks if ".rim." in p["id"]]
    assert {p["element"] for p in decks} == {"deck_n", "deck_court", "deck_w"}
    assert len(rims) == 3
    for p in boards:
        V, c = _world(house, p)
        assert p["category"] == "Structure"
        assert V[:, 2].max() == pytest.approx(0.0, abs=1e-6)  # flush with the bedroom floor (the datum)
        assert V[:, 2].min() == pytest.approx(-1.5 * INCH, abs=1e-6)
    grade = -5 * INCH  # fin_grade is 99'-7"
    for p in rims:
        V, c = _world(house, p)
        assert V[:, 2].max() == pytest.approx(-1.5 * INCH, abs=1e-6)  # under the boards
        assert V[:, 2].min() < grade - 3 * INCH  # carried into the ground


def test_boards_run_along_the_wall_and_meet_on_the_mitre(house):
    pts = house["points"]
    # one stretch's frame: x along the glass, y out from it
    p = next(p for p in house["placements"] if p["id"] == "deck_n.deck.0.1")  # pav_tr.v0 -> v1
    M = np.array(p["matrix"])
    d = np.subtract(pts["pav_tr.v1"], pts["pav_tr.v0"])
    assert abs(np.dot(M[:2, 0], d / np.linalg.norm(d))) == pytest.approx(1.0, abs=1e-9)
    # neighbouring stretches touch along a line (the mitre), never overlap
    a = _plan(house, lambda q: q["id"] == "deck_n.deck.0.0")
    b = _plan(house, lambda q: q["id"] == "deck_n.deck.0.1")
    assert a.intersection(b).area < 1e-6
    assert a.buffer(1e-4).intersection(b.buffer(1e-4)).length > 0.9  # a shared edge about the deck's width long
    # the outer board is whole: 5 1/2" from the deck's edge in to the first gap
    V, c = _world(house, p)
    local_y = (V[:, :2] - M[:2, 3]) @ M[:2, 1]
    assert local_y.max() == pytest.approx(4 * FT, abs=1e-6)


def test_slab_is_cut_back_to_the_glass_under_the_decks(house):
    deck = _plan(house, lambda q: q["element"].startswith("deck") and ".rim." not in q["id"])
    slab = _plan(house, lambda q: q["id"].startswith("slab."))
    assert deck.intersection(slab).area < 1e-4
    pts = house["points"]
    # the deck starts at the glass: just outside a glazed side is deck, not slab
    v0, v1 = np.array(pts["pav_tl.v1"]), np.array(pts["pav_tl.v2"])
    mid = (v0 + v1) / 2
    out = mid - np.array(pts["pav_tl"])
    out /= np.linalg.norm(out)
    assert deck.contains(Point(*(mid + out * 0.1)))
    assert not slab.contains(Point(*(mid + out * 0.1)))


def test_open_court_is_not_paved(house):
    """The floor's gap-closing only fills gaps a flat roof covers: the court
    between the living room and the north and center pavilions stays ground."""
    pts = house["points"]
    court = np.mean([pts[k] for k in ("pav_living.v0", "pav_tl.arc0.start", "pav_tr.arc0.start", "pav_center.v1")], axis=0)
    slab = _plan(house, lambda q: q["id"].startswith("slab."))
    deck = _plan(house, lambda q: q["element"].startswith("deck"))
    assert not slab.contains(Point(*court))
    assert not deck.contains(Point(*court))
    # the halls under the flat roofs are still floored
    hall = np.mean([pts[k] for k in ("pav_living.arc0.start", "pav_living.v1", "pav_tl.arc0.start", "tower_stair.end")], axis=0)
    assert slab.contains(Point(*hall))


def test_planting_keeps_off_the_decks(house):
    deck = _plan(house, lambda q: q["element"].startswith("deck"))
    outline = unary_union([Polygon(r).buffer(0) for r in house["site"]["outline"]])
    assert deck.difference(outline.buffer(1e-3)).area < 1e-3


def test_zones_mitre_on_the_bisector():
    # a right-angle chain, deck on the left: the inner corner's mitre runs at 45 degrees
    zones = run_zones([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0)], -1, 1.0)
    assert zones[0].area == pytest.approx(4.0 + 0.5, abs=1e-9)  # outside a convex turn the band widens
    assert zones[0].intersection(zones[1]).area == pytest.approx(0.0, abs=1e-12)
    assert zones[0].intersection(zones[1]).length == pytest.approx(2**0.5, abs=1e-9)


def test_deck_runs_on_past_the_end_column_to_the_stone(house):
    """Owner: bring the deck to the edge of the building at pav_tr's last
    column; its end is cut on the pavilion's radial line, along the end of
    the stone arc beyond the column."""
    deck = _plan(house, lambda q: q["element"] == "deck_n")
    assert deck.distance(Point(house["points"]["pav_tr.arc0.end"])) < 0.1
    c, v5 = np.array(house["points"]["pav_tr"]), np.array(house["points"]["pav_tr.v5"])
    u = (v5 - c) / np.linalg.norm(v5 - c)
    # the outer corner sits on the radial line through the column
    far = v5 + u * (4 * FT / u[0])
    assert deck.distance(Point(far)) < 0.03
    # and the deck court's end lies along the south-east pavilion's arc end the same way
    court = _plan(house, lambda q: q["element"] == "deck_court")
    assert court.distance(Point(house["points"]["pav_br.arc0.end"])) < 0.1


def test_radial_ends_must_be_run_ends():
    spec = load_spec(ROOT / "projects" / "example-house" / "house.yaml")
    data = spec.model_dump(mode="json", exclude_none=True)
    for el in data["elements"]:
        if el["id"] == "deck_n":
            el["radial_ends"] = ["pav_tr.v0"]
    with pytest.raises(ValueError, match="radial end 'pav_tr.v0' is not a pavilion vertex at the end of a run"):
        BuildingSpec.model_validate(data)


def test_deck_types_are_checked():
    spec = load_spec(ROOT / "projects" / "example-house" / "house.yaml")
    data = spec.model_dump(mode="json", exclude_none=True)
    for el in data["elements"]:
        if el["id"] == "deck_n":
            el["rim"] = "no_such_type"
    with pytest.raises(ValueError, match="deck_n: unknown type 'no_such_type'"):
        BuildingSpec.model_validate(data)
