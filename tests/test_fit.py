"""Fitting the pieces to one another: after the resolver's last pass, no two
pieces of the building fill the same space, except glass run into the frame
or post it is set into."""

import numpy as np
import pytest

from architectworks.resolve import resolve
from architectworks.resolve.clean import GLASS, MIN_OVERLAP_M3, SET_INTO, _solid, _world, kind_of, rank_of
from architectworks.geom import mesh as g
from architectworks.resolve.model import Model, Placement
from architectworks.spec import load_spec
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def house():
    return resolve(load_spec(ROOT / "projects" / "example-house" / "house.yaml"))


def _solids(resolved):
    model = Model()
    out = []
    for c in resolved["components"]:
        model.components[c["name"]] = type("C", (), {"mesh": g.Mesh([tuple(v) for v in c["mesh"]["verts"]], [tuple(f) for f in c["mesh"]["faces"]], c["mesh"]["face_mat"])})()
    for p in resolved["placements"]:
        if p["category"] in ("Ground", "Fixtures", "Furnishings") or p["element"] == "aw":
            continue
        pl = Placement(p["id"], p["component"], p["category"], p["matrix"], p["element"], p["basis"], p["confidence"], p["source"])
        v, tris, slots = _world(model, pl)
        out.append((pl, _solid(v, tris, [0] * len(tris)), v.min(axis=0), v.max(axis=0)))
    return out


def test_no_two_pieces_of_the_house_overlap(house):
    pieces = _solids(house)
    lo = np.array([p[2] for p in pieces])
    hi = np.array([p[3] for p in pieces])
    clashes = []
    for i, (a, sa, alo, ahi) in enumerate(pieces):
        for j in np.nonzero(np.all(hi > alo - 1e-4, axis=1) & np.all(lo < ahi + 1e-4, axis=1))[0]:
            if j <= i:
                continue
            b, sb = pieces[j][0], pieces[j][1]
            ka, kb = kind_of(a.id), kind_of(b.id)
            if (ka in GLASS and kb in SET_INTO) or (kb in GLASS and ka in SET_INTO):
                continue
            v = (sa ^ sb).volume()
            if v > MIN_OVERLAP_M3 * 5:  # a little slack for rounding the meshes to micrometres
                clashes.append((round(v * 1e6), a.id, b.id))
    assert not clashes, sorted(clashes, reverse=True)[:10]


def test_fitting_is_reported(house):
    fit = house["derived"]["fit"]
    assert fit["cut"] > 100
    # neighbouring cones meet in a valley on the line midway between them
    assert fit["cuts"]["pav_center.roof_conical"]["midway"] and fit["cuts"]["pav_br.roof_conical"]["midway"]
    # rafters stop at the ring they bear on, and so do the barges over the cones' cut edges
    assert "pav_tl.ring" in fit["cuts"]["pav_tl.rafter.hip.v1"]["round"]
    assert "pav_tl.ring" in fit["cuts"]["pav_tl.barge.v0"]["round"]
    # two neighbours' barges meet on the midway line, like their cones
    assert fit["cuts"]["pav_br.barge.v2"].get("midway") and fit["cuts"]["pav_center.barge.v5"].get("midway")
    # the flat roof is cut round the cones carried down onto it
    assert {"pav_center.roof_conical", "pav_br.roof_conical"} <= set(fit["cuts"]["roof_hall_s.roof"]["round"])


@pytest.mark.parametrize(
    "pid, element, rank",
    [
        ("pav_tl.wall.arc", "pav_tl", 100),
        ("pav_tl.column.v3", "pav_tl", 95),
        ("pav_tl.rafter.cone.07", "pav_tl", 64),
        ("pav_tl.header.s2", "pav_tl", 81),
        ("link_tl_tr.header", "link_tl_tr", 80),
        ("roof_hall_s.skylight0.glass", "roof_hall_s", 85),
        ("pav_living.end_wall1", "pav_living", 50),
        ("pav_tl.door.s0", "pav_tl", 30),
        ("pav_tl.barge.v0", "pav_tl", 91),
        ("pav_living.barge.1", "pav_living", 91),
        ("pav_tr.pane.v5", "pav_tr", 30),
        ("pav_tr.frame.v5", "pav_tr", 70),
    ],
)
def test_ranks_follow_the_order_of_building(pid, element, rank):
    assert rank_of(Placement(pid, "x", "Structure", [], element, "rule", "high", {})) == rank
