"""Phase 1, step 2: flat roofs, the skylight, the flues, and the elevations.

The flues are the independent check: their plan positions come from the
roof plan, and the elevation fits (made only from the skylight domes and the
lettered levels) must put them where the elevations draw them.
"""

import importlib.util
import math

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from architectworks.geom import mesh as g
from architectworks.resolve import resolve
from architectworks.resolve.roofs import roof_above
from architectworks.spec import load_spec
from architectworks.spec.model import BuildingSpec
from tests.conftest import ROOT

HOUSE = ROOT / "projects" / "example-house" / "house.yaml"
FT = 0.3048
IN = 0.0254


@pytest.fixture(scope="module")
def house_spec():
    return load_spec(HOUSE)


@pytest.fixture(scope="module")
def house(house_spec):
    return resolve(house_spec)


def _placements(house, element):
    return [p for p in house["placements"] if p["element"] == element]


def _world_verts(house, p):
    comp = next(c for c in house["components"] if c["name"] == p["component"])
    m = np.array(p["matrix"])
    v = np.array(comp["mesh"]["verts"])
    return (m[:3, :3] @ v.T).T + m[:3, 3]


def test_sphere_and_cylinder_are_closed():
    s = g.sphere(0.5, 24, 12)
    assert g.is_closed(s) and g.is_planar(s)
    assert g.volume(s) == pytest.approx(4 / 3 * math.pi * 0.125, rel=0.04)
    c = g.cylinder(0.15, 0.0, 2.0, 24)
    assert g.is_closed(c) and g.volume(c) == pytest.approx(math.pi * 0.15**2 * 2.0, rel=0.02)


def test_flat_roofs_cover_the_halls(house):
    roofs = house["derived"]["flat_roofs"]
    assert set(roofs) == {"roof_hall_n", "roof_hall_nw", "roof_hall_s"}
    top = (107 + 2 / 12 - 100) * FT
    for rid, info in roofs.items():
        assert info["parts"] == 1, rid
        assert info["top_m"] == pytest.approx(top, abs=1e-4)
        verts = _world_verts(house, _placements(house, rid)[0])
        assert verts[:, 2].max() == pytest.approx(top, abs=1e-4)
        assert verts[:, 2].min() == pytest.approx(top - 8 * IN, abs=1e-4)
    # the music room and the halls round it: about 400 sq ft
    assert 29.0 < roofs["roof_hall_s"]["area_m2"] < 42.0
    # the strip between the north pavilions: about 5 ft wide and 15 ft long,
    # with its round end, most of it now under the cones carried down onto it
    assert 2.0 < roofs["roof_hall_n"]["area_m2"] < 10.0


def test_flat_roofs_stop_where_pavilion_roofs_rise_above_them(house_spec, house):
    """No flat roof is left inside the part of a pavilion's roof that is
    higher than it: rebuild that region from the pavilion roofs alone."""
    from architectworks.resolve.model import Model, Placement
    from architectworks.geom.mesh import Mesh

    model = Model()
    comps = {c["name"]: c for c in house["components"]}
    for p in house["placements"]:
        if p["category"] == "Roof" and p["element"].startswith("pav_"):
            c = comps[p["component"]]
            if p["component"] not in model.components:
                from architectworks.resolve.model import Component

                model.components[p["component"]] = Component(p["component"], "Roof", Mesh([tuple(v) for v in c["mesh"]["verts"]], [tuple(f) for f in c["mesh"]["faces"]]), "M", [], True, {})
            model.placements.append(Placement(p["id"], p["component"], "Roof", p["matrix"], p["element"], "rule", "high", {}))
    top = (107 + 2 / 12 - 100) * FT
    above = roof_above(model, top, skip_element="")
    for rid in house["derived"]["flat_roofs"]:
        verts = _world_verts(house, _placements(house, rid)[0])
        upper = verts[np.isclose(verts[:, 2], top)]
        inside = [Point(x, y) for x, y in upper[:, :2] if above.buffer(-0.02).contains(Point(x, y))]
        assert not inside, f"{rid}: {len(inside)} vertices under a pavilion roof"


def test_skylight_is_a_gable_on_the_music_room_roof(house):
    glass = next(p for p in house["placements"] if p["id"] == "roof_hall_s.skylight0.glass")
    v = _world_verts(house, glass)
    top = (107 + 2 / 12 - 100) * FT
    rise = (2 + 5 / 12) * FT
    assert v[:, 2].min() == pytest.approx(top, abs=1e-3)
    assert v[:, 2].max() == pytest.approx(top + rise, abs=0.03)
    music = np.array(house["points"]["cp_music"])
    assert np.hypot(*(v[:, :2].mean(axis=0) - music)) < 4.0  # on the music room roof
    # glass on both slopes: low edges either side of the ridge, 2'-8" apart
    ridge_y = v[v[:, 2] > top + rise - 0.01][:, 1].mean()
    low = v[v[:, 2] < top + 0.01][:, 1]
    assert low.min() < ridge_y - 0.3 and low.max() > ridge_y + 0.3
    assert low.max() - low.min() == pytest.approx((2 + 8 / 12) * FT, abs=0.01)
    # the ridge beam's tips turn up 7" past the ends
    frame = next(p for p in house["placements"] if p["id"] == "roof_hall_s.skylight0.frame")
    f = _world_verts(house, frame)
    beam_top = top + rise + 4 * IN
    assert f[:, 2].max() == pytest.approx(beam_top + 7 * IN, abs=0.02)
    assert np.ptp(f[:, 0]) == pytest.approx((8 + 6 / 12 + 4) * FT, abs=0.08)  # 8'-6" plus 2'-0" each end, tips tilted


def test_roof_is_open_under_the_skylight(house):
    """The glass stands over a hole through the roof and its ceiling, lined
    by a curb the depth of the roof, so the room below sees the sky."""
    glass = next(p for p in house["placements"] if p["id"] == "roof_hall_s.skylight0.glass")
    centre = _world_verts(house, glass)[:, :2].mean(axis=0)
    (roof,) = [p for p in _placements(house, "roof_hall_s") if p["id"] == "roof_hall_s.roof"]
    comp = next(c for c in house["components"] if c["name"] == roof["component"])
    v = _world_verts(house, roof)
    top = (107 + 2 / 12 - 100) * FT
    covered = [Polygon(v[list(f), :2]) for f in comp["mesh"]["faces"] if len(f) >= 3 and all(abs(v[i, 2] - top) < 1e-4 for i in f)]
    assert covered and not any(t.buffer(-1e-6).contains(Point(*centre)) for t in covered)
    frame = next(p for p in house["placements"] if p["id"] == "roof_hall_s.skylight0.frame")
    f = _world_verts(house, frame)
    assert f[:, 2].min() == pytest.approx(top - 8 * IN, abs=1e-4)  # the curb reaches the ceiling


@pytest.mark.parametrize("flue, top_ft", [("flue_n", 115 + 3 / 12), ("flue_s", 114 + 8 / 12)])
def test_flues_rise_from_the_cores_to_their_ball_caps(house, flue, top_ft):
    parts = {p["id"].split(".")[1]: p for p in _placements(house, flue)}
    assert set(parts) == {"flue", "turbine"}
    # the ball is a turbine ventilator, its own piece round the pipe's axis so that it can turn
    pipe, head = _world_verts(house, parts["flue"]), _world_verts(house, parts["turbine"])
    assert parts["turbine"]["category"] == "Fixtures"
    assert np.allclose(np.array(parts["turbine"]["matrix"])[:2, 3], house["points"][flue])
    assert head[:, 2].min() == pytest.approx(pipe[:, 2].max(), abs=1e-6)
    v = np.vstack([pipe, head])
    assert v[:, 2].max() == pytest.approx((top_ft - 100) * FT, abs=2e-3)
    assert v[:, 2].min() == pytest.approx((105 + 8 / 12 - 100) * FT, abs=1e-4)  # top of the core
    core = "core_n" if flue == "flue_n" else "core_s"
    centre = np.array(house["points"][flue])
    assert np.hypot(*(centre - np.array(house["points"][core]))) < (1 + 7 / 12 - 6 / 12) * FT  # pipe inside the core
    width = 2 * np.hypot(*(head[:, :2] - house["points"][flue]).T).max()
    assert width == pytest.approx((1 + 7 / 12) * FT, rel=0.01)  # the ball is the widest part
    # where the pipe passes up through the flat roof, a collar seals it
    roof = "roof_hall_n" if flue == "flue_n" else "roof_hall_s"
    assert any(p["id"] == f"{roof}.flashing.{flue}" for p in house["placements"])


def test_new_stone_walls_close_the_music_room(house):
    for lid in ("link_living_music", "link_music_br"):
        (wall,) = _placements(house, lid)
        v = _world_verts(house, wall)
        assert v[:, 2].max() == pytest.approx((106 + 6 / 12 - 100) * FT, abs=1e-4)
        assert v[:, 2].min() == pytest.approx(-(1 + 8 / 12) * FT, abs=1e-4)  # from the music room floor


def test_flat_roof_needs_known_points(house_spec):
    data = house_spec.model_dump(mode="json")
    for el in data["elements"]:
        if el["id"] == "roof_hall_n":
            el["outline"][0] = "no_such_point"
    spec = BuildingSpec.model_validate(data)
    with pytest.raises(ValueError, match="unknown point 'no_such_point'"):
        resolve(spec)


def test_flue_type_must_be_a_flue(house_spec):
    data = house_spec.model_dump(mode="json")
    for el in data["elements"]:
        if el["id"] == "flue_n":
            el["type"] = "wall_stone"
    with pytest.raises(ValueError, match="is a wall, expected a flue"):
        BuildingSpec.model_validate(data)


# ---- elevations ----------------------------------------------------------------

needs_cv2 = pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="needs the sheets extra (OpenCV)")


@pytest.fixture(scope="module")
def fits(house_spec, house):
    from architectworks import sheets
    from architectworks.units import to_metres

    datum = house_spec.levels[house_spec.datum].elev
    levels = {k: to_metres(lv.elev - datum) for k, lv in house_spec.levels.items()}
    return sheets.fit_elevations(ROOT / "projects" / "example-house" / "sheets" / "exterior-elevations.calib.yaml", house["points"], levels, float(datum) / 12)


@needs_cv2
def test_elevation_fits_are_consistent(fits):
    for name, v in fits["views"].items():
        across, up = v["px_per_ft"]
        assert 14.0 < across < 16.5 and 14.0 < up < 16.5, name
        assert abs(across - up) / up < 0.05, name  # one drawing scale, one photo
        worst = max(abs(e) for part in v["residual_px"].values() for e in part.values())
        assert worst < 6.0, (name, v["residual_px"])


@needs_cv2
@pytest.mark.parametrize("view, flue, drawn_x, drawn_top_y", [
    ("southwest", "flue_s", 586.5, 254), ("southwest", "flue_n", 993.2, 245),
    ("northwest", "flue_n", 733.2, 707), ("northwest", "flue_s", 768.0, 718),
])
def test_elevations_put_the_flues_where_they_are_drawn(fits, house, view, flue, drawn_x, drawn_top_y):
    """The fits know nothing about the flues; the flues' plan positions come
    from the roof plan and their heights from both elevations together."""
    v = fits["views"][view]
    x, y = house["points"][flue]
    h = x * v["h_axis"][0] + y * v["h_axis"][1]
    sx, bx = v["x"]
    px = sx * h + bx
    assert px == pytest.approx(drawn_x, abs=4.0)
    top = max(_world_verts(house, p)[:, 2].max() for p in house["placements"] if p["element"] == flue)
    sy, by, tilt = v["y"]
    assert sy * top + by + tilt * px == pytest.approx(drawn_top_y, abs=5.0)


@needs_cv2
def test_compare_elevation_lays_the_drawing_over_a_render(fits, tmp_path):
    """A fake render: an opaque box covering one pavilion dome's position."""
    import cv2

    from architectworks import sheets

    v = fits["views"]["southwest"]
    ppm, h0, ztop = 60.0, -16.0, 6.0
    rgba = np.zeros((480, 1200, 4), np.uint8)
    rgba[200:470, 300:900] = (90, 90, 90, 255)
    (tmp_path / "preview").mkdir()
    cv2.imwrite(str(tmp_path / "preview" / "r.png"), rgba)
    render = {"looking": "-X", "file": "preview/r.png", "h0_m": h0, "z_top_m": ztop, "px_per_m": ppm, "size": [1200, 480]}
    drawing = sheets.load_elevation_sheet(ROOT / "projects" / "example-house" / "sheets" / "exterior-elevations.calib.yaml")
    res = sheets.compare_elevation(v, render, tmp_path, drawing, tmp_path / "c.jpg", "Southwest")
    img = cv2.imread(str(tmp_path / "c.jpg"))
    assert img.shape[1] == 1200 and img.shape[0] == 3 * (480 + 44)
    assert 0.0 < res["drawing_ink_inside_model"] < 1.0


# ---- round 3: trellis, lantern, rings, eaves ---------------------------------------


@pytest.mark.parametrize("pav, n_cols, n_sides", [("pav_tl", 4, 3), ("pav_tr", 4, 3), ("pav_center", 4, 3), ("pav_br", 4, 3)])
def test_trellis_on_the_glazed_sides(house, pav, n_cols, n_sides):
    brackets = [p for p in _placements(house, pav) if ".trellis.bracket." in p["id"]]
    slats = [p for p in _placements(house, pav) if ".trellis.slats." in p["id"]]
    assert (len(brackets), len(slats)) == (n_cols, n_sides)
    centre = np.array(house["points"][pav])
    header_bottom = (107 + 1.5 / 12 - 100) * FT - 6 * IN
    for b in brackets:
        v = _world_verts(house, b)
        assert v[:, 2].min() == pytest.approx(header_bottom, abs=1e-4)
        assert v[:, 2].max() == pytest.approx(header_bottom + 4 * IN, abs=1e-4)
        vid = b["id"].rsplit(".v", 1)[1]
        col = np.array(house["points"][f"{pav}.v{vid}"])
        reach = np.hypot(*(v[:, :2] - col).T).max()
        if b["id"] in house["derived"]["fit"]["cuts"]:
            # where it meets the next pavilion's trellis it stops on the line
            # midway between them; where a flat roof runs over it, at the roof
            assert reach < (3 + 4 / 12) * FT + 0.03
        else:
            assert reach == pytest.approx((3 + 4 / 12) * FT, abs=0.03)  # to the outside of the bracket
        assert np.hypot(*(v[:, :2].mean(axis=0) - centre)) > np.hypot(*(col - centre))  # outward
    v = _world_verts(house, slats[0])
    assert v[:, 2].min() == pytest.approx(header_bottom + 4 * IN, abs=1e-4)  # on top of the brackets
    assert house["derived"][pav]["trellis_slats_per_side"] == 3


def test_living_room_lantern(house):
    parts = [p for p in _placements(house, "pav_living") if ".lantern." in p["id"]]
    kinds = {p["id"].split(".lantern.")[1].split(".")[0] for p in parts}
    assert kinds == {"post", "header", "glass", "roof"}
    assert sum(1 for p in parts if ".lantern.roof." in p["id"]) == 4
    hdr = next(p for p in parts if ".lantern.header." in p["id"])
    assert _world_verts(house, hdr)[:, 2].max() == pytest.approx((109 + 8 / 12 - 100) * FT, abs=1e-4)
    roof = next(p for p in parts if ".lantern.roof." in p["id"])
    assert _world_verts(house, roof)[:, 2].max() == pytest.approx((111 + 10.75 / 12 - 100) * FT, abs=0.06)  # meets the ring (plus the glass)


def test_rings_are_cor_ten_bands_standing_above_the_roofing(house):
    comps = {c["name"]: c for c in house["components"]}
    for pav in ("pav_tl", "pav_tr", "pav_center", "pav_br", "pav_living"):
        ring = next(p for p in _placements(house, pav) if p["id"].endswith(".ring"))
        dome = next(p for p in _placements(house, pav) if p["id"].endswith(".skylight"))
        assert comps[ring["component"]]["material_slots"] == ["M_CorTen"]
        band_top = _world_verts(house, ring)[:, 2].max()
        assert _world_verts(house, dome)[:, 2].min() == pytest.approx(band_top, abs=1e-4)
        cone = next(p for p in _placements(house, pav) if p["id"].endswith(".roof_conical"))
        assert band_top - _world_verts(house, cone)[:, 2].max() == pytest.approx(5 * IN, abs=0.01)


def test_eaves_cover_the_rafter_tails_and_close_the_wall_top(house):
    for pav in ("pav_tl", "pav_tr", "pav_center", "pav_br", "pav_living"):
        fascia = next(p for p in _placements(house, pav) if p["id"].endswith(".fascia"))
        frieze = next(p for p in _placements(house, pav) if p["id"].endswith(".frieze"))
        tails = [p for p in _placements(house, pav) if ".rafter.cone." in p["id"]]
        lowest_tail = min(_world_verts(house, t)[:, 2].min() for t in tails)
        assert _world_verts(house, fascia)[:, 2].min() <= lowest_tail + 1e-3
        fv = _world_verts(house, frieze)
        assert fv[:, 2].min() == pytest.approx((105 + 8 / 12 - 100) * FT, abs=1e-4)  # from the top of masonry


# ---- round 6: barges on the cut edges, glass where the arc ends past the column ----


def _radii(house, p, pav):
    c = np.array(house["points"][pav])
    return np.linalg.norm(_world_verts(house, p)[:, :2] - c, axis=1)


@pytest.mark.parametrize("pav, ids", [("pav_tl", ["v0", "v3"]), ("pav_tr", ["v2", "v5"]), ("pav_center", ["v2", "v5"]), ("pav_br", ["v2", "v5"]), ("pav_living", ["0", "1"])])
def test_barges_cap_the_cones_cut_edges_from_ring_to_eave(house, pav, ids):
    pl = {p["id"]: p for p in _placements(house, pav)}
    comps = {c["name"]: c for c in house["components"]}
    ring = pl[f"{pav}.ring"]
    r_ring = _radii(house, ring, pav).max()
    cone_top = _world_verts(house, pl[f"{pav}.roof_conical"])[:, 2].max()
    for k in ids:
        b = pl[f"{pav}.barge.{k}"]
        assert comps[b["component"]]["material_slots"] == ["M_Redwood"]
        r = _radii(house, b, pav)
        assert r.min() == pytest.approx(r_ring, abs=0.03)  # butts the ring
        # its top is flush with the roofing where it leaves the ring
        assert _world_verts(house, b)[:, 2].max() == pytest.approx(cone_top, abs=0.03)
        if k.startswith("v"):  # the glass roof's last hip: the barge stands in for it
            assert f"{pav}.rafter.hip.{k}" not in pl
    # where the cut ends over a stone arc, the barge runs out over the end of the fascia
    if pav in ("pav_tr", "pav_living"):
        fascia_out = _radii(house, pl[f"{pav}.fascia"], pav).max()
        b = pl[f"{pav}.barge.{'v5' if pav == 'pav_tr' else '1'}"]
        assert _radii(house, b, pav).max() == pytest.approx(fascia_out, abs=0.02)


def test_glass_closes_the_slot_between_the_end_column_and_the_stone(house):
    """Foundation plan, beside pav_tr's last column: "... where glass
    intersects mas. wall (typ.)" -- the arc ends about 2' past the column,
    and glass, not stone, closes the slot."""
    pl = {p["id"]: p for p in _placements(house, "pav_tr")}
    comps = {c["name"]: c for c in house["components"]}
    pane, frame = pl["pav_tr.pane.v5"], pl["pav_tr.frame.v5"]
    assert comps[pane["component"]]["material_slots"] == ["M_Glass"]
    assert comps[frame["component"]]["material_slots"] == ["M_DoorFrame"]
    r = _radii(house, pane, "pav_tr")
    R_c = 8 * FT + 10 * IN
    R_in = 11 * FT + 8 * IN - 12 * IN  # inside face of the 8" block plus facing
    assert r.min() < R_c + 9 * IN  # from the column's outer face (it stands 8" out from its centre point)
    assert r.max() > R_in - 2 * IN  # into the wall's inside face
    # on the column's radial line, under the barge
    v = _world_verts(house, pane)
    c = np.array(house["points"]["pav_tr"])
    ang = np.degrees(np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0])) % 360
    assert ang.min() == pytest.approx(330.0, abs=0.5) and ang.max() == pytest.approx(330.0, abs=0.5)
    barge = _world_verts(house, pl["pav_tr.barge.v5"])
    assert v[:, 2].max() <= barge[:, 2].max() - 8 * IN
    assert v[:, 2].min() == pytest.approx(_world_verts(house, pl["pav_tr.column.v5"])[:, 2].min(), abs=1e-4)


def test_glazed_return_needs_a_glazed_column_beside_the_arc_end(house_spec):
    data = house_spec.model_dump(mode="json", exclude_none=True)
    for el in data["elements"]:
        if el["id"] == "pav_tr":
            el["stone_arcs"][0]["glazed_returns"]["ends"] = ["start"]
    with pytest.raises(ValueError, match="pav_tr: the arc's start is not beside a glazed column"):
        resolve(BuildingSpec.model_validate(data))


# ---- round 4: doors, blocking, the ring junction, the lantern beam ----------------


def test_glazed_sides_are_framed_sliding_pairs(house):
    comps = {c["name"]: c for c in house["components"]}
    for pav, n in (("pav_tl", 3), ("pav_tr", 3), ("pav_center", 3), ("pav_br", 3), ("pav_living", 3)):
        doors = [p for p in _placements(house, pav) if ".door.s" in p["id"]]
        frames = [p for p in _placements(house, pav) if ".door_frame.s" in p["id"]]
        assert len(doors) == len(frames) == n
        glass = comps[doors[0]["component"]]["mesh"]
        # two sashes: two panes on tracks either side of the glazing line
        assert len(glass["faces"]) == 12
        ys = sorted({round(v[1], 4) for v in glass["verts"]})
        assert ys[0] < 0 < ys[-1]
        assert comps[frames[0]["component"]]["material_slots"] == ["M_DoorFrame"]


def test_blocking_closes_the_gap_between_header_and_glass(house):
    header_top = (107 + 1.5 / 12 - 100) * FT
    for pav in ("pav_tl", "pav_tr", "pav_center", "pav_br"):
        blocks = [p for p in _placements(house, pav) if ".blocking.s" in p["id"]]
        assert len(blocks) == 3
        v = _world_verts(house, blocks[0])
        assert v[:, 2].min() == pytest.approx(header_top, abs=1e-4)
        glass = next(p for p in _placements(house, pav) if ".roof_glass.s" in p["id"])
        assert v[:, 2].max() == pytest.approx(_world_verts(house, glass)[:, 2].min(), abs=1e-3)  # up to the glass


@pytest.mark.parametrize("pav", ["pav_tl", "pav_tr", "pav_center", "pav_br", "pav_living"])
def test_glass_meets_the_ring_along_a_level_line(house, pav):
    """Every point where a glass facet reaches the ring is at the top of the
    ring, so the roof meets the round ring level all the way round."""
    ring = next(p for p in _placements(house, pav) if p["id"].endswith(".ring"))
    rv = _world_verts(house, ring)
    centre = rv[:, :2].mean(axis=0)
    r_out = np.hypot(*(rv[:, :2] - centre).T).max()
    facets = [p for p in _placements(house, pav) if ".roof_glass.s" in p["id"] or ".lantern.roof." in p["id"]]
    assert facets
    for f in facets:
        v = _world_verts(house, f)
        at_ring = v[np.isclose(np.hypot(*(v[:, :2] - centre).T), r_out, atol=1e-3)]
        assert len(at_ring) >= 9
        lows = at_ring[:, 2]
        # bottom and top of the glass only (to within the ring's facets: fitted
        # to the many-sided ring, the glass dips a millimetre between its corners)
        assert np.ptp(np.round(lows, 4)) <= 0.0254 + 2.5e-3


def test_living_room_lantern_sits_on_one_long_beam(house):
    (beam,) = _placements(house, "living_lantern_beam")
    v = _world_verts(house, beam)
    assert v[:, 2].max() == pytest.approx((109 + 8 / 12 - 100) * FT, abs=1e-4)
    assert np.ptp(v[:, 1]) == pytest.approx((23 + 5.5 / 12 - 18 - 6.5 / 12) * FT, abs=0.01)
    headers = [p["id"] for p in _placements(house, "pav_living") if ".lantern.header." in p["id"]]
    assert "pav_living.lantern.header.s5" not in headers and len(headers) == 3
