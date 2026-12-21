"""Living roofs: the flat roofs' top is a planted mat (moss and stonecrop,
a texture made here), with small Big Sur succulents set into it, clear of
the edges, the flue, the skylight and the higher roofs' eaves."""

import numpy as np
import pytest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from architectworks import texgen
from architectworks.assets import wanted
from architectworks.resolve import resolve
from architectworks.resolve.roofs import _clip_above, _skylight_opening
from architectworks.spec import load_spec
from tests.conftest import ROOT

FLAT = ("roof_hall_n", "roof_hall_nw", "roof_hall_s")


def roof_plants(house):
    """What grows on the roofs; the list also holds the pots indoors."""
    return [e for e in house["site"]["roof_planting"] if not e["roof"].startswith("interior_")]


@pytest.fixture(scope="module")
def spec():
    return load_spec(ROOT / "projects" / "example-house" / "house.yaml")


@pytest.fixture(scope="module")
def house(spec):
    return resolve(spec)


def _top_faces(house, pred, up=0.9):
    comps = {c["name"]: c for c in house["components"]}
    polys, zs = [], []
    for p in house["placements"]:
        if not pred(p):
            continue
        c = comps[p["component"]]
        M = np.array(p["matrix"])
        V = (M[:3, :3] @ np.array(c["mesh"]["verts"]).T).T + M[:3, 3]
        for f in c["mesh"]["faces"]:
            P = V[f]
            n = np.cross(P[1] - P[0], P[2] - P[0])
            if np.linalg.norm(n) > 1e-12 and n[2] / np.linalg.norm(n) > up:
                polys.append(Polygon(P[:, :2]).buffer(0))
                zs.append(P[:, 2].max())
    return unary_union(polys), zs


def test_flat_roofs_are_planted_mats(house):
    comps = {c["name"]: c for c in house["components"]}
    for rid in FLAT:
        p = next(p for p in house["placements"] if p["id"] == f"{rid}.roof")
        assert comps[p["component"]]["material_slots"][0] == "M_LivingRoof"  # the ceiling under it stays redwood
    assert house["materials"]["M_LivingRoof"]["roughness"] == pytest.approx(0.85)


def test_plants_stand_on_the_roof_clear_of_its_edges(house):
    planting = roof_plants(house)
    assert {e["roof"] for e in planting} == set(FLAT)
    assert {e["model"] for e in planting} == {"sedum_spathulifolium", "dudleya_caespitosa", "dudleya_farinosa"}
    for rid in FLAT:
        roof, zs = _top_faces(house, lambda p, rid=rid: p["id"] == f"{rid}.roof")
        top = max(zs)
        inner = roof.buffer(-6 * 0.0254 + 1e-3)
        for e in (e for e in planting if e["roof"] == rid):
            for x, y, z, rot, scale in e["points"]:
                assert z == pytest.approx(top, abs=1e-3)
                assert inner.contains(Point(x, y)), (rid, e["model"], x, y)
                assert 0.0 <= rot < 2 * np.pi
    living = {rid: house["derived"]["flat_roofs"][rid]["living"] for rid in FLAT}
    s = living["roof_hall_s"]
    assert s["plantable_m2"] > 20
    assert sum(s["plants"].values()) == pytest.approx(s["plantable_m2"] * (4.5 + 1.0 + 0.8), rel=0.1)


def test_plants_keep_out_of_the_skylight_flue_and_eaves(house, spec):
    pts = np.array([p[:2] for e in roof_plants(house) for p in e["points"]])
    # nothing under a higher roof, or within 10" of where one comes down
    # (the cones run on under the flat roofs: only what rises above counts)
    z = roof_plants(house)[0]["points"][0][2]
    comps = {c["name"]: c for c in house["components"]}
    above = []
    for p in house["placements"]:
        if p["category"] != "Roof" or p["element"].startswith("roof_hall"):
            continue
        c = comps[p["component"]]
        M = np.array(p["matrix"])
        V = (M[:3, :3] @ np.array(c["mesh"]["verts"]).T).T + M[:3, 3]
        for f in c["mesh"]["faces"]:
            clipped = _clip_above([tuple(V[i]) for i in f], z + 1e-3)
            if len(clipped) >= 3 and Polygon(clipped).buffer(0).area > 1e-9:
                above.append(Polygon(clipped).buffer(0))
    near = unary_union(above).buffer(10 * 0.0254 - 2e-3)
    assert not any(near.contains(Point(*q)) for q in pts)
    # the skylight and its curb, and the flue's collar
    # (the ridge beam runs 2' past the glass, high overhead: plants may stand under its tips)
    roof_s = next(el for el in spec.elements if el.id == "roof_hall_s")
    sky = unary_union([_skylight_opening(spec, sk)[0] for sk in roof_s.skylights])
    assert not any(sky.buffer(0.15).contains(Point(*q)) for q in pts)
    flue = house["points"]["flue_s"]
    assert np.min(np.hypot(pts[:, 0] - flue[0], pts[:, 1] - flue[1])) > 0.25


def test_drifts_cover_the_whole_roof(house):
    """The drifts spread over each roof: no stretch of the music-room roof is
    left bare, the hall north of it included."""
    pts = np.array([p[:2] for e in roof_plants(house) if e["roof"] == "roof_hall_s" for p in e["points"]])
    hall = np.mean([house["points"][k] for k in ("pav_living.v4", "pav_center.arc0.start")], axis=0)
    assert np.min(np.hypot(pts[:, 0] - hall[0], pts[:, 1] - hall[1])) < 1.2


def test_assets_fetch_the_roof_plants_and_make_the_mat(spec):
    w = wanted(spec)
    assert {"sedum_spathulifolium", "dudleya_caespitosa", "dudleya_farinosa"} <= set(w["natives"])
    assert ("big_sur_living_roof", "2k") in w["generated"]


def test_living_roof_texture_tiles_and_is_in_range():
    maps = texgen.living_roof(px=256, tile_m=1.2)
    for k in ("diff", "nor", "rough", "arm", "disp"):
        assert np.all((maps[k] >= 0) & (maps[k] <= 1)), k
    assert maps["diff"].shape == (256, 256, 3)
    assert 0.005 < maps["relief_m"] < 0.05
    # greens and reds and blue-greys, not one flat colour
    assert maps["diff"].reshape(-1, 3).std(axis=0).min() > 0.03
    assert maps["rosettes"] > 100
