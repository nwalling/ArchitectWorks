"""Inside faces: the stone walls are plastered on the room side, and the roof
deck shows as redwood boards from below (owner's directions)."""

import math

import pytest

from architectworks.geom import mesh as g
from architectworks.resolve import resolve
from architectworks.spec import load_spec
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def resolved():
    return resolve(load_spec(ROOT / "projects" / "example-house" / "house.yaml"))


def comp(resolved, name):
    comps = resolved["components"]
    return comps[name] if isinstance(comps, dict) else next(c for c in comps if c["name"] == name)


def faces(c, slot):
    m = c["mesh"]
    return [[m["verts"][i] for i in f] for f, s in zip(m["faces"], m["face_mat"]) if s == slot]


def test_stone_arcs_are_plastered_on_the_room_side(resolved):
    c = comp(resolved, "SM_EH_PavLiving_WallStoneArc")
    assert c["material_slots"] == ["M_StoneNative", "M_PlasterCream"]
    inner = faces(c, 1)
    radius = lambda f: [math.hypot(v[0], v[1]) for v in f]
    r_in = min(min(radius(f)) for f in faces(c, 0) + inner)
    assert inner and all(abs(r - r_in) < 1e-4 for f in inner for r in radius(f))
    # and nothing else: the outside, the top and the ends stay stone
    assert not any(all(abs(r - r_in) < 1e-4 for r in radius(f)) for f in faces(c, 0))


def test_the_hearth_is_not_plastered(resolved):
    c = comp(resolved, "SM_EH_Hearth_WallStone")
    assert c["material_slots"] == ["M_StoneNative"]


def test_roof_undersides_are_redwood_decking(resolved):
    for name, top in (("SM_EH_PavCenter_RoofConical", "M_ShingleComposition"), ("SM_EH_RoofHallN", "M_RoofBuiltUp")):
        c = comp(resolved, name)
        assert c["material_slots"] == [top, "M_RedwoodDeck"]
        m = g.Mesh([tuple(v) for v in c["mesh"]["verts"]], [tuple(f) for f in c["mesh"]["faces"]], c["mesh"]["face_mat"])
        for f, s in zip(m.faces, m.face_mat):
            n = g.face_normal(m, f)
            length = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
            if length < 2e-6:
                continue  # a hairline face (under 1 mm2) left by fitting the roof round its neighbours
            # the ceiling faces down, the roofing up; a face where the roof
            # was cut to fit round a neighbour may be either
            if n[2] < -0.9 * length:
                assert s == 1
            elif n[2] > -0.5 * length:
                assert s == 0


def test_a_link_wall_is_plastered_toward_the_house(resolved):
    """The masonry link between the living room and the music room closes
    the outside: its plaster faces the middle of the house."""
    pl = next(p for p in resolved["placements"] if p["id"] == "link_living_music.wall")
    c = comp(resolved, pl["component"])
    lined = faces(c, 1)
    assert lined
    inner = [v for f in lined for v in f]
    M = pl["matrix"]
    world = lambda v: [sum(M[r][k] * (list(v) + [1.0])[k] for k in range(4)) for r in range(3)]
    centre = [sum(world(v)[i] for v in inner) / len(inner) for i in range(2)]
    pav = [p for p in resolved["placements"] if p["element"].startswith("pav_")]
    xs = [p["matrix"][0][3] for p in pav]
    ys = [p["matrix"][1][3] for p in pav]
    middle = (sum(xs) / len(xs), sum(ys) / len(ys))
    other = [v for f in faces(c, 0) for v in f]
    far = max(other, key=lambda v: math.dist(world(v)[:2], middle))
    assert math.dist(centre, middle) < math.dist(world(far)[:2], middle)
