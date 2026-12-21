"""Textures and the site: sun, north, texture coordinates, asset fetching,
terrain and planting rules."""

import hashlib
import importlib.util
import json
import math
from collections import defaultdict

import numpy as np
import pytest

from architectworks import assets
from architectworks.resolve import resolve
from architectworks.site import plan_direction, sun_position
from architectworks.spec import load_spec
from tests.conftest import ROOT

HOUSE = ROOT / "projects" / "example-house" / "house.yaml"


@pytest.fixture(scope="module")
def spec():
    return load_spec(HOUSE)


@pytest.fixture(scope="module")
def house(spec):
    return resolve(spec)


def test_sun_at_solar_noon_on_the_solstice():
    """At 38.5 N the noon sun on the June solstice stands 90 - 38.5 + 23.44
    degrees up, due south; at 122.7 W on Pacific daylight time that is about
    13:12 by the clock."""
    best = max(((sun_position(38.5, -122.7, -7, "2026-06-21", f"13:{m:02d}"), m) for m in range(0, 30)), key=lambda t: t[0][1])
    (az, el), minute = best
    assert el == pytest.approx(90 - 38.5 + 23.44, abs=0.3)
    assert az == pytest.approx(180, abs=3)
    assert 5 <= minute <= 20


def test_afternoon_sun_is_in_the_south_west():
    az, el = sun_position(38.5, -122.7, -7, "2026-09-20", "16:30")
    assert 235 < az < 255 and 25 < el < 35


def test_true_north_from_the_drawings(house):
    # the roof plan's arrow points south toward the sheet's upper right
    north = house["site"]["north"]
    assert north == pytest.approx([-math.sqrt(0.5), -math.sqrt(0.5)], abs=1e-9)
    # and the elevations' names agree: south-west is plan +X, north-west plan -Y
    assert plan_direction(225.0, 225.0) == pytest.approx((1.0, 0.0), abs=1e-9)
    assert plan_direction(225.0, 315.0) == pytest.approx((0.0, -1.0), abs=1e-9)


def test_site_in_resolved_output(house):
    site = house["site"]
    assert site["grade_m"] == pytest.approx(-(5 / 12) * 0.3048, abs=1e-6)  # 99'-7"
    sun = site["sun"]["direction"]
    # a late-summer morning, as in the owner's photograph: high in the
    # south-east, which is up the plan sheet
    assert sun[1] > 0.5 and sun[2] > 0.75
    assert len(site["planting"]) >= 10 and site["outline"]


def test_shingle_courses_run_level(house):
    """On a cone roof, every vertex at one height has the same v, so the
    shingle courses are level."""
    comp = next(c for c in house["components"] if c["name"].endswith("_PavTl_RoofConical"))
    assert comp["mesh"]["uv_mode"] == "cone"
    verts, faces, uvs = comp["mesh"]["verts"], comp["mesh"]["faces"], comp["mesh"]["uv"]
    by_z = defaultdict(set)
    for f, fuv in zip(faces, uvs):
        pts = [verts[i] for i in f]
        n = np.cross(np.subtract(pts[1], pts[0]), np.subtract(pts[2], pts[0]))
        n = n / np.linalg.norm(n)
        if 0.25 < abs(n[2]) < 0.98:
            for (x, y, z), (u, v) in zip(pts, fuv):
                by_z[(n[2] > 0, round(z, 4))].add(v)  # top and underside apart
    assert by_z and all(max(vs) - min(vs) <= 0.005 for vs in by_z.values())  # within 5 mm


def test_curved_walls_wrap(house):
    comp = next(c for c in house["components"] if c["name"].endswith("_PavTl_WallStoneArc"))
    assert comp["mesh"]["uv_mode"] == "cylinder"
    verts, faces = comp["mesh"]["verts"], comp["mesh"]["faces"]
    us = []
    for f, fuv in zip(faces, comp["mesh"]["uv"]):
        pts = [verts[i] for i in f]
        n = np.cross(np.subtract(pts[1], pts[0]), np.subtract(pts[2], pts[0]))
        if abs(n[2]) / np.linalg.norm(n) < 0.7:  # the wall faces, not the top and bottom
            us += [u for u, v in fuv]
    # the arc's outside is 11'-8" plus 5" of facing over 238..303 degrees, plus its short returns
    arc = math.radians(65) * (11 + 13 / 12) * 0.3048
    assert arc <= max(us) - min(us) <= arc * 1.15


def test_spec_names_textures_and_plants(spec):
    want = assets.wanted(spec)
    ids = {t for t, _ in want["textures"]}
    assert {"roof_slates_02", "withered_grass", "sapele_veneer", "white_stucco"} <= ids
    # the river rock is made here, not downloaded
    assert ("big_sur_river_rock", "2k") in want["generated"] and "big_sur_river_rock" not in ids
    assert "island_tree_01" in want["models"] and "fir_tree_01" in want["models"]


def test_download_checks_the_md5(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"x" * 1000)
    good = hashlib.md5(src.read_bytes()).hexdigest()
    dest = tmp_path / "out" / "a.bin"
    assert assets._download(src.as_uri(), good, dest, lambda *_: None) == 1000
    assert assets._download(src.as_uri(), good, dest, lambda *_: None) == 0  # already there
    with pytest.raises(IOError, match="md5"):
        assets._download(src.as_uri(), "0" * 32, tmp_path / "out" / "b.bin", lambda *_: None)
    assert not (tmp_path / "out" / "b.bin").exists()


def test_resolved_assets_reads_the_index(spec, tmp_path):
    (tmp_path / "textures" / "roof_slates_02").mkdir(parents=True)
    for m in ("diff", "nor", "rough"):
        (tmp_path / "textures" / "roof_slates_02" / f"roof_slates_02_{m}_2k.jpg").write_bytes(b"jpg")
    idx = {"textures": {"roof_slates_02": {"dimensions_mm": [2000, 2000], "resolution": "2k", "maps": {m: f"textures/roof_slates_02/roof_slates_02_{m}_2k.jpg" for m in ("diff", "nor", "rough")}}}, "models": {}}
    (tmp_path / "index.json").write_text(json.dumps(idx))
    found = assets.resolved_assets(spec, tmp_path)
    assert list(found["materials"]) == ["M_ShingleComposition"]
    assert found["materials"]["M_ShingleComposition"]["tile_m"] == pytest.approx(2.0)
    assert assets.resolved_assets(spec, tmp_path / "nothing") is None


def test_river_rock_is_made_here_and_tiles(spec, tmp_path):
    """The river rock set is generated (no photo library has rounded Big Sur
    cobbles in mortar), written like a downloaded set, and repeats without
    a seam: its edges match the opposite edges as well as neighbouring rows do."""
    from architectworks import texgen

    m = texgen.river_rock(px=256, tile_m=1.6, seed=3)
    h = m["disp"]
    inner = np.abs(np.diff(h, axis=0)).mean()
    assert np.abs(h[0] - h[-1]).mean() < 2.5 * inner and np.abs(h[:, 0] - h[:, -1]).mean() < 2.5 * inner
    assert 0.6 < (h > 0.2).mean() < 0.95  # mostly stone, with mortar between
    assert 0.02 < m["relief_m"] < 0.06
    entry = texgen.write("big_sur_river_rock", tmp_path, "1k", lambda *_: None)
    assert set(entry["maps"]) == {"diff", "nor", "rough", "arm", "disp"}
    assert all((tmp_path / v).exists() for v in entry["maps"].values())
    assert entry["dimensions_mm"] == [1600, 1600]
    (tmp_path / "index.json").write_text(json.dumps({"textures": {"big_sur_river_rock": entry}, "models": {}}))
    found = assets.resolved_assets(spec, tmp_path)
    assert found["materials"]["M_StoneNative"]["asset"] == "big_sur_river_rock"
    assert found["materials"]["M_StoneNative"]["tile_m"] == pytest.approx(1.6)


@pytest.fixture(scope="module")
def landscape():
    if importlib.util.find_spec("bpy") is None:
        pytest.skip("needs bpy")
    spec_ = importlib.util.spec_from_file_location("aw_landscape_test", ROOT / "blendgen" / "landscape.py")
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    return mod


def invented(site: dict) -> dict:
    """The site with invented rolling ground (the example now stands on
    surveyed ground, which these tests do not fetch)."""
    t = {**site["terrain"], "source": "invented", "relief_m": 1.5, "wavelength_m": 40.0, "fall": [1.0, 0.0], "grade": 0.04, "hills_m": 60.0}
    return {**site, "terrain": t}


def test_terrain_pad_and_planting_bands(house, landscape):
    site = invented(house["site"])
    T = landscape.Terrain(site)
    X, Y = np.meshgrid(np.linspace(T.cx - 25, T.cx + 25, 120), np.linspace(T.cy - 25, T.cy + 25, 120))
    X, Y = X.ravel(), Y.ravel()
    d = landscape._seg_distance(X, Y, site["outline"])
    Z = T.height(X, Y, d)
    pad = site["terrain"]["pad_m"]
    on_pad = (d > 0.2) & (d < pad - 0.2)
    assert on_pad.sum() > 100 and np.allclose(Z[on_pad], site["grade_m"])
    # under the building the ground drops below the sunken music room's slab,
    # but not until 0.3 m inside the footprints (the outline is 0.3 m out)
    under = d < -T.UNDER
    assert under.sum() > 100 and Z[under].max() < -0.61
    away = landscape._seg_distance(X, Y, site["sunken"]) > 0.15
    assert np.allclose(Z[(d > -T.UNDER + 0.05) & (d < 0.2) & away], site["grade_m"])
    assert np.allclose(Z[(d > -0.3) & (d < 0.2)], site["grade_m"])  # never outside the walls
    # and the grid is fine enough there that the slope between stays inside
    xs, _ = T.grid()
    assert np.diff(xs[np.abs(xs - T.cx) < T.R0]).max() <= T.UNDER - 0.3 + 1e-9
    # beyond the pad it eases into the terrain
    assert np.abs(Z[d > pad + site["terrain"]["blend_m"]] - site["grade_m"]).max() > 0.05
    # scattered plants keep to their band and their spacing
    plant = {"count": 12, "near_m": 10.0, "far_m": 60.0, "spacing_m": 12.0}
    pts = landscape.scatter(T, plant, 3)
    d = landscape._seg_distance(pts[:, 0], pts[:, 1], site["outline"])
    assert len(pts) == 12 and d.min() >= 10.0 and d.max() <= 60.0
    gaps = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1)) + np.eye(len(pts)) * 1e9
    assert gaps.min() >= 12.0


def test_no_ground_shows_in_the_sunken_room(house, landscape):
    """Wherever you can see the music room's floor, or stand against its
    walls, every corner of the ground's grid cell there is below the slab."""
    from shapely.geometry import MultiPoint, Polygon, box
    from shapely.ops import unary_union

    T = landscape.Terrain(invented(house["site"]))
    room = unary_union([Polygon(r) for r in house["site"]["sunken"]])
    comps = {c["name"]: c for c in house["components"]}
    walls = []
    for p in house["placements"]:
        if p["category"] in ("Structure", "Envelope"):
            M, mesh = np.array(p["matrix"]), comps[p["component"]]["mesh"]
            v = np.array(mesh["verts"]) @ M[:3, :3].T + M[:3, 3]
            if v[:, 2].min() < -0.4 and MultiPoint(v[:, :2]).convex_hull.intersects(room):  # standing on that floor
                walls.append(unary_union([q for q in (Polygon(v[f][:, :2]) for f in mesh["faces"]) if q.is_valid and q.area > 1e-6]))
    assert len(walls) > 2
    clear = room.difference(unary_union(walls)).buffer(-0.02)
    xs, ys = T.grid()
    x0, y0, x1, y1 = clear.bounds
    xs, ys = xs[(xs > x0 - 0.3) & (xs < x1 + 0.3)], ys[(ys > y0 - 0.3) & (ys < y1 + 0.3)]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = T.height(X.ravel(), Y.ravel()).reshape(X.shape)
    slab = sunken_slab_bottom(house)
    bad = [(round(float(xs[i]), 2), round(float(ys[j]), 2)) for i in range(len(xs) - 1) for j in range(len(ys) - 1) if Z[i : i + 2, j : j + 2].max() > slab and clear.intersects(box(xs[i], ys[j], xs[i + 1], ys[j + 1]))]
    assert bad == []


def sunken_slab_bottom(house):
    """The underside of the sunken slab."""
    (p,) = [p for p in house["placements"] if p["id"] == "slab.ff_music"]
    c = next(c for c in house["components"] if c["name"] == p["component"])
    return p["matrix"][2][3] + c["bounds"]["min"][2]


def test_camera_foregrounds_stay_clear(house, landscape):
    """Trees, shrubs and rocks keep out of the wedge between an eye-level
    camera and the building; grass (no spacing) does not."""
    site = invented(house["site"])
    T = landscape.Terrain(site)
    cam, tgt = (T.cx + 40.0, T.cy), (T.cx, T.cy)
    views = [(cam, tgt, 12.0)]
    shrub = {"count": 30, "near_m": 3.0, "far_m": 40.0, "spacing_m": 2.0}
    pts = landscape.scatter(T, shrub, 5, views)
    assert len(pts) == 30 and not landscape.in_view(pts[:, 0], pts[:, 1], views).any()
    # the wedge is narrow at the camera and wide at the building
    assert landscape.in_view(np.array([T.cx + 38.0, T.cx + 5.0]), np.array([T.cy + 1.0, T.cy + 12.0]), views).all()
    assert not landscape.in_view(np.array([T.cx + 38.0, T.cx + 50.0]), np.array([T.cy + 4.0, T.cy]), views).any()
    grass = {"count": 400, "near_m": 3.0, "far_m": 40.0, "spacing_m": 0.0}
    g = landscape.scatter(T, grass, 5, views)
    assert landscape.in_view(g[:, 0], g[:, 1], views).any()


def test_ground_cover_thins_toward_its_far_edge(house, landscape):
    T = landscape.Terrain(house["site"])
    grass = {"count": 3000, "near_m": 2.0, "far_m": 40.0, "spacing_m": 0.0}
    g = landscape.scatter(T, grass, 9)
    d = landscape._seg_distance(g[:, 0], g[:, 1], house["site"]["outline"])
    inner, outer = ((d >= 2) & (d < 21)).sum(), ((d >= 30) & (d <= 40)).sum()
    assert inner > 1000 and outer < inner * 0.25


def test_texture_search_noise_is_counted_not_kept():
    from architectworks.cli import quiet_texture_search

    text = "a\nFailed to open dir (x): /y\nb\nFailed to open dir (x): /z"
    assert quiet_texture_search(text).splitlines() == ["a", "b", "(2 'Failed to open dir' lines from the FBX importer's texture search left out)"]
    assert quiet_texture_search("a\nb") == "a\nb"


def test_hdri_sun_is_found_where_it_is(tmp_path):
    cv2 = pytest.importorskip("cv2")
    h, w = 64, 128
    img = np.full((h, w, 3), 0.5, np.float32)
    # sun at u = 0.25 (Blender angle +90 degrees: plan +Y), 30 degrees up
    row, col = int(round((0.5 - 30 / 180) * h)), int(0.25 * w)
    img[row, col] = 5000.0
    path = tmp_path / "sky.hdr"
    assert cv2.imwrite(str(path), img)
    sun = assets.hdri_sun(path)
    assert sun["angle_deg"] == pytest.approx(90.0, abs=3.0)
    assert sun["elevation_deg"] == pytest.approx(30.0, abs=3.0)
    assert sun["horizon_rgb"] == pytest.approx([0.5, 0.5, 0.5], abs=0.02)


def test_materials_carry_their_finish(house):
    m = house["materials"]
    assert m["M_Glass"]["transmission"] == 1.0 and m["M_Glass"]["ior"] == pytest.approx(1.52)
    assert m["M_DoorFrame"]["metallic"] == 1.0
    assert m["M_StoneNative"]["transmission"] == 0.0


def test_flat_roof_fascia_runs_round_the_drawn_edge_only(house):
    comps = {c["name"]: c for c in house["components"]}
    fascia = [n for n in comps if n.endswith("_Fascia") and "Roof" in n and "Pav" not in n]
    assert len(fascia) == 3
    for n in fascia:
        c = comps[n]
        assert c["material_slots"] == ["M_Redwood"]
        top = max(v[2] for v in c["mesh"]["verts"])
        roof = comps[n.removesuffix("_Fascia")]
        assert top == pytest.approx(max(v[2] for v in roof["mesh"]["verts"]) + 0.0254, abs=1e-4)


# ---- real ground -------------------------------------------------------------


def test_plan_points_land_on_the_map():
    """The plan's anchor is the site's latitude and longitude; a point 100 m
    along the drawings' north is 100 m north on the map, and east is a
    quarter turn clockwise from it."""
    from architectworks import realsite

    lat, lon = 36.2364, -121.8047
    m_lat, m_lon = realsite.metres_per_degree(lat)
    assert m_lat == pytest.approx(110_963, rel=1e-3) and m_lon == pytest.approx(89_894, rel=1e-3)
    meta = {"lat": lat, "lon": lon, "layers": {"x": {"extent": [lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01], "size": [1000, 1000], "kind": "dem"}}}
    g = realsite.Ground(meta, ".", (5.0, -7.0), 225.0)
    c, r = g.to_pixel("x", 5.0, -7.0)
    assert (float(c), float(r)) == pytest.approx((499.5, 499.5))
    n = (math.cos(math.radians(225)), math.sin(math.radians(225)))
    c, r = g.to_pixel("x", 5.0 + 100 * n[0], -7.0 + 100 * n[1])
    assert float(c) == pytest.approx(499.5) and float(r) == pytest.approx(499.5 - 100 / m_lat / 0.02 * 1000)
    e = (n[1], -n[0])  # a quarter turn clockwise
    c, r = g.to_pixel("x", 5.0 + 100 * e[0], -7.0 + 100 * e[1])
    assert float(c) == pytest.approx(499.5 + 100 / m_lon / 0.02 * 1000) and float(r) == pytest.approx(499.5)


def test_land_cover_from_the_photographs():
    from architectworks import realsite

    # false colour (NIR, red, green), true colour, elevation
    cases = {
        "canopy": ((0.6, 0.2, 0.2), (0.15, 0.22, 0.12), 80.0),
        "scrub": ((0.45, 0.3, 0.3), (0.4, 0.42, 0.33), 80.0),
        "grass": ((0.45, 0.4, 0.4), (0.5, 0.45, 0.35), 80.0),
        "bare": ((0.62, 0.62, 0.6), (0.7, 0.68, 0.62), 80.0),
        "water": ((0.1, 0.2, 0.3), (0.05, 0.2, 0.3), 0.2),
    }
    ir = np.array([v[0] for v in cases.values()])
    rgb = np.array([v[1] for v in cases.values()])
    z = np.array([v[2] for v in cases.values()])
    got = [realsite.COVER[k] for k in realsite.classify(ir, rgb, z)]
    assert got == list(cases)


def test_clearing_replaces_what_stands_at_the_pin(tmp_path):
    """A pale square (a roof, a drive) at the pin, in scrub with a band of
    trees across the north: the clearing borrows ground from elsewhere, so
    nothing bare is left round the house, and past the clearing the
    photographs are untouched."""
    import cv2

    from architectworks import realsite

    lat, lon, n = 36.0, -121.0, 400  # 2 m pixels, 800 m across
    m_lat, m_lon = realsite.metres_per_degree(lat)
    ext = [lon - 400 / m_lon, lat - 400 / m_lat, lon + 400 / m_lon, lat + 400 / m_lat]
    rng = np.random.default_rng(1)
    rgb = np.full((n, n, 3), (0.42, 0.42, 0.33)) + rng.normal(0, 0.01, (n, n, 3))
    ir = np.full((n, n, 3), (0.45, 0.30, 0.30))
    rows = slice(n // 2 - 120, n // 2 - 60)  # trees, 120-240 m north
    rgb[rows], ir[rows] = (0.12, 0.2, 0.1), (0.6, 0.15, 0.2)
    sq = slice(n // 2 - 8, n // 2 + 8)
    rgb[sq, sq], ir[sq, sq] = (0.8, 0.8, 0.78), (0.6, 0.6, 0.6)  # the old house
    cv2.imwrite(str(tmp_path / "photo.png"), (rgb[..., ::-1] * 255).astype(np.uint8))
    cv2.imwrite(str(tmp_path / "ir.png"), (ir[..., ::-1] * 255).astype(np.uint8))
    cv2.imwrite(str(tmp_path / "dem.tif"), np.full((n, n), 150.0, np.float32))
    L = lambda f, kind: {"file": f, "extent": ext, "size": [n, n], "kind": kind}  # noqa: E731
    meta = {"lat": lat, "lon": lon, "layers": {"dem_near": L("dem.tif", "dem"), "dem_far": L("dem.tif", "dem"), "photo_near": L("photo.png", "NaturalColor"), "infrared_near": L("ir.png", "FalseColorComposite")}}
    g = realsite.Ground(meta, tmp_path, (0.0, 0.0), 0.0)  # plan +X is north here

    def dist(X, Y):
        return np.hypot(X, Y) - 5.0  # a round house, 5 m across

    X, Y = np.meshgrid(np.linspace(-30, 30, 61), np.linspace(-30, 30, 61))
    assert np.any(g.cover(X, Y) == realsite.COVER.index("bare"))
    off, score = g.find_patch(dist, 40.0, (-5, -5, 5, 5), reach=300.0)
    g.clear_round(dist, 25.0, 40.0, off)
    c = g.cover(X, Y)
    assert not np.any(c == realsite.COVER.index("bare")) and not np.any(c == realsite.COVER.index("canopy"))
    far = np.array([60.0, -80.0]), np.array([10.0, 90.0])
    g2 = realsite.Ground(meta, tmp_path, (0.0, 0.0), 0.0)
    assert np.allclose(g.sample("photo_near", *far), g2.sample("photo_near", *far))


def test_photographs_regraded_to_the_season():
    """Each cover takes its September colour at the photograph's own light
    and dark (relative to that cover's usual); water keeps the photograph's;
    a forced cover (mown grass over scrub) takes grass's colour."""
    from architectworks import realsite

    n = 64
    ir = np.zeros((n, n, 3))
    rgb = np.zeros((n, n, 3))
    z = np.full((n, n), 80.0)
    ir[:, : n // 2], rgb[:, : n // 2] = (0.45, 0.4, 0.4), (0.3, 0.45, 0.3)  # green grass in the photograph
    ir[:, n // 2 :], rgb[:, n // 2 :] = (0.45, 0.3, 0.3), (0.25, 0.3, 0.2)  # scrub
    rgb[:, : n // 2] *= np.linspace(0.8, 1.2, n)[:, None, None]  # light and dark down the image
    z[:4] = 0.2  # a strip of sea
    out = realsite.season(rgb, ir, z)
    assert np.allclose(out[:4], rgb[:4])  # water as photographed
    straw = np.array(realsite.SEASON["grass"])
    mid = out[n // 2 - 8 : n // 2 + 8, 4:12].mean((0, 1))
    assert np.abs(mid / mid.sum() - (0.8 * straw / straw.sum() + 0.2 * rgb[n // 2, 8] / rgb[n // 2, 8].sum())).max() < 0.02
    assert out[n - 6, 8].sum() > out[6, 8].sum()  # the photograph's light and dark survive
    cover = realsite.classify(ir, rgb, z)
    cover[:, n // 2 :] = realsite.COVER.index("grass")  # mown
    mown = realsite.season(rgb, ir, z, cover=cover)
    s = mown[20:40, n - 12 : n - 4].mean((0, 1))
    assert np.abs(s / s.sum() - mid / mid.sum()).max() < 0.03  # straw-coloured


def test_mown_ground_round_the_house(tmp_path):
    from architectworks import realsite

    lat, lon, n = 36.0, -121.0, 100
    m_lat, m_lon = realsite.metres_per_degree(lat)
    ext = [lon - 100 / m_lon, lat - 100 / m_lat, lon + 100 / m_lon, lat + 100 / m_lat]
    import cv2

    cv2.imwrite(str(tmp_path / "p.png"), np.full((n, n, 3), (60, 80, 80), np.uint8))  # BGR: green-grey scrub
    cv2.imwrite(str(tmp_path / "i.png"), np.full((n, n, 3), (70, 70, 140), np.uint8))  # NIR high
    cv2.imwrite(str(tmp_path / "d.tif"), np.full((n, n), 100.0, np.float32))
    L = lambda f, kind: {"file": f, "extent": ext, "size": [n, n], "kind": kind}  # noqa: E731
    meta = {"lat": lat, "lon": lon, "layers": {"dem_near": L("d.tif", "dem"), "dem_far": L("d.tif", "dem"), "photo_near": L("p.png", "NaturalColor"), "infrared_near": L("i.png", "FalseColorComposite")}}
    g = realsite.Ground(meta, tmp_path, (0.0, 0.0), 0.0)
    X, Y = np.meshgrid(np.linspace(-60, 60, 121), np.linspace(-60, 60, 121))
    assert not np.any(g.cover(X, Y) == realsite.COVER.index("grass"))
    g.mow(lambda X, Y: np.hypot(X, Y) - 5.0, 20.0)
    c = g.cover(X, Y)
    r = np.hypot(X, Y) - 5.0
    grass = c == realsite.COVER.index("grass")
    assert grass[r < 15].all() and not grass[r > 25].any()
    edge = grass[(r > 17) & (r < 23)]
    assert 0.1 < edge.mean() < 0.9  # the edge wanders


def test_crowns_keep_out_of_the_view_too(landscape):
    views = [((0.0, 0.0), (30.0, 0.0), 8.0)]
    # a tree 2 m beside the camera's line, 3 m in front: its trunk is out
    # of the wedge, its crown is not
    assert not landscape.in_view(np.array([3.0]), np.array([3.5]), views)[0]
    assert landscape.in_view(np.array([3.0]), np.array([3.5]), views, margin=3.0)[0]


def test_photograph_sees_the_left_bedroom_on_the_left(house):
    """The owner's photograph looks north from the south side of the pad;
    the south pavilion (the sketched left bedroom) stands near the middle of
    the picture and the south-east one to its right, as sketched."""
    (ph,) = house["site"]["photos"]
    assert ph["direction"] == pytest.approx(plan_direction(225.0, ph["heading_deg"]), abs=1e-9)
    pts = house["points"]
    tn = house["site"]["true_north_deg"]

    def across(name):
        dx, dy = pts[name][0] - ph["at"][0], pts[name][1] - ph["at"][1]
        bearing = (tn - math.degrees(math.atan2(dy, dx))) % 360
        return (bearing - ph["heading_deg"] + 180) % 360 - 180  # degrees right of the middle

    left, right = across("cp_tr"), across("cp_tl")
    half = ph["fov_deg"] / 2
    assert -half < left < right < half and right - left > 8
    assert abs(left) < 5  # the sketch's left bedroom is centred at x 800 of 1472
    # and the camera stands about 30 m south of the house's middle
    middle = np.mean([pts[k] for k in ("cp_tl", "cp_tr", "cp_center", "cp_br", "cp_living", "cp_music")], axis=0)
    off = np.asarray(ph["at"]) - middle
    north = np.asarray(house["site"]["north"])
    assert 20 < -off @ north < 40


def test_bare_pad_where_nothing_grows(tmp_path):
    from architectworks import realsite

    lat, lon, n = 36.0, -121.0, 100
    m_lat, m_lon = realsite.metres_per_degree(lat)
    ext = [lon - 100 / m_lon, lat - 100 / m_lat, lon + 100 / m_lon, lat + 100 / m_lat]
    import cv2

    cv2.imwrite(str(tmp_path / "p.png"), np.full((n, n, 3), (60, 80, 80), np.uint8))  # scrub
    cv2.imwrite(str(tmp_path / "i.png"), np.full((n, n, 3), (70, 70, 140), np.uint8))
    cv2.imwrite(str(tmp_path / "d.tif"), np.full((n, n), 100.0, np.float32))
    L = lambda f, kind: {"file": f, "extent": ext, "size": [n, n], "kind": kind}  # noqa: E731
    meta = {"lat": lat, "lon": lon, "layers": {"dem_near": L("d.tif", "dem"), "dem_far": L("d.tif", "dem"), "photo_near": L("p.png", "NaturalColor"), "infrared_near": L("i.png", "FalseColorComposite")}}
    g = realsite.Ground(meta, tmp_path, (0.0, 0.0), 0.0)
    X, Y = np.meshgrid(np.linspace(-60, 60, 121), np.linspace(-60, 60, 121))
    g.lay_bare(lambda X, Y: np.maximum(np.abs(X), np.abs(Y)) - 20.0)  # a 40 m square
    bare = g.cover(X, Y) == realsite.COVER.index("bare")
    r = np.maximum(np.abs(X), np.abs(Y))
    assert bare[r < 18].all() and not bare[r > 22].any()
    assert np.array_equal(g.bare_inside(X, Y), bare)


def test_planting_in_a_compass_sector(house, landscape):
    """A stand limited by bearing grows only in its sector (seen from the
    middle of the building), wrapping through north."""
    T = landscape.Terrain(invented(house["site"]))
    stand = {"count": 60, "near_m": 5.0, "far_m": 60.0, "spacing_m": 4.0, "bearing": [300.0, 60.0]}
    pts = landscape.scatter(T, stand, 4)
    a = np.degrees(np.arctan2(pts[:, 1] - T.cy, pts[:, 0] - T.cx))
    bearing = (house["site"]["true_north_deg"] - a) % 360
    assert len(pts) == 60 and ((bearing >= 300) | (bearing <= 60)).all()
    assert (bearing > 330).any() and (bearing < 30).any()


def test_a_model_planted_twice_is_loaded_once(landscape, tmp_path):
    """Two plantings of the same model share one copy of its meshes (a fir
    is 200 MB); different material controls still get a copy of their own."""
    import bpy

    mesh = bpy.data.meshes.new("twig")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    coll = bpy.data.collections.new("twig_LOD0")
    coll.objects.link(bpy.data.objects.new("twig", mesh))
    blend = str(tmp_path / "twig.blend")
    bpy.data.libraries.write(blend, {coll})
    sources = bpy.data.collections.new("SOURCES_TEST")
    first = landscape.plant_source(sources, blend, {"model": "twig"}, print)
    again = landscape.plant_source(sources, blend, {"model": "twig"}, print)
    other = landscape.plant_source(sources, blend, {"model": "twig", "controls": {"Dead Amount": 0.5}}, print)
    assert first is again and other is not first
    assert len(sources.children) == 2


def test_a_photographed_stand_may_stand_in_a_line_of_sight(house, landscape):
    """Trees keep out of a camera's line of sight to the building, unless
    a photograph shows them there; even then the first 15 m in front of the
    camera stay clear."""
    T = landscape.Terrain(invented(house["site"]))
    cam = (T.cx + 40.0, T.cy)
    views = [(cam, (T.cx, T.cy), 10.0)]
    stand = {"count": 400, "near_m": 2.0, "far_m": 45.0, "spacing_m": 3.0}
    kept_out = landscape.scatter(T, stand, 5, views)
    shown = landscape.scatter(T, dict(stand, clear_views=False), 5, views)
    wedge = lambda p: landscape.in_view(p[:, 0], p[:, 1], views)
    assert not wedge(kept_out).any() and wedge(shown).any()
    near_cam = [(cam, (cam[0] - 15.0, cam[1]), 0.0)]
    assert not landscape.in_view(shown[:, 0], shown[:, 1], near_cam).any()


def test_preview_cameras_hide_the_plants_in_their_line_of_sight(house, landscape, tmp_path):
    """A camera the planting did not keep clear for (the previews) can hide
    the spaced plants in its line of sight while it renders; they come back
    afterwards, and ground cover (no spacing) is never hidden."""
    import bpy

    mesh = bpy.data.meshes.new("cone")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 3)], [], [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
    coll = bpy.data.collections.new("cone_LOD0")
    coll.objects.link(bpy.data.objects.new("cone", mesh))
    blend = str(tmp_path / "cone.blend")
    bpy.data.libraries.write(blend, {coll})
    T = landscape.Terrain(invented(house["site"]))
    T.xs, T.ys = np.linspace(T.cx - 100, T.cx + 100, 5), np.linspace(T.cy - 100, T.cy + 100, 5)
    T.Z = np.zeros((5, 5))  # flat ground is enough here
    scene = bpy.context.scene
    plants = bpy.data.collections.new("PLANTS_TEST")
    scene.collection.children.link(plants)
    sources = bpy.data.collections.new("SOURCES_HIDE_TEST")
    base = {"model": "cone", "count": 150, "near_m": 2.0, "far_m": 40.0, "scale": [1.0, 1.0]}
    landscape.plant(T, plants, sources, blend, dict(base, spacing_m=3.0), 3, print)
    landscape.plant(T, plants, sources, blend, dict(base, spacing_m=0.0), 4, print)
    trees, cover = sorted((o for o in plants.objects), key=lambda o: -o["aw_spacing"])

    def shown(ob):
        dg = bpy.context.evaluated_depsgraph_get()
        return sum(1 for i in dg.object_instances if i.is_instance and i.parent and i.parent.original == ob)

    before = shown(trees), shown(cover)
    assert before[0] > 0 and before[1] > 0
    views = [((T.cx + 35.0, T.cy), (T.cx, T.cy), 8.0)]
    n = landscape.hide_in_view(views)
    after = shown(trees), shown(cover)
    assert n > 0 and after[0] == before[0] - n and after[1] == before[1]
    landscape.hide_in_view()
    assert (shown(trees), shown(cover)) == before


def test_gravel_beds_round_the_house_on_the_pad(tmp_path):
    """terrain.beds: gravel out to about ``out`` from the building, its edge
    wandering, kept a little inside the bare pad; nothing wild grows in it."""
    from architectworks import realsite

    lat, lon, n = 36.0, -121.0, 100
    m_lat, m_lon = realsite.metres_per_degree(lat)
    ext = [lon - 100 / m_lon, lat - 100 / m_lat, lon + 100 / m_lon, lat + 100 / m_lat]
    import cv2

    cv2.imwrite(str(tmp_path / "p.png"), np.full((n, n, 3), (60, 80, 80), np.uint8))  # scrub
    cv2.imwrite(str(tmp_path / "i.png"), np.full((n, n, 3), (70, 70, 140), np.uint8))
    cv2.imwrite(str(tmp_path / "d.tif"), np.full((n, n), 100.0, np.float32))
    L = lambda f, kind: {"file": f, "extent": ext, "size": [n, n], "kind": kind}  # noqa: E731
    meta = {"lat": lat, "lon": lon, "layers": {"dem_near": L("d.tif", "dem"), "dem_far": L("d.tif", "dem"), "photo_near": L("p.png", "NaturalColor"), "infrared_near": L("i.png", "FalseColorComposite")}}
    g = realsite.Ground(meta, tmp_path, (0.0, 0.0), 0.0)
    X, Y = np.meshgrid(np.linspace(-60, 60, 241), np.linspace(-60, 60, 241))
    house = np.hypot(X, Y) - 5.0  # a round house 10 m across
    assert not g.in_beds(X, Y).any() and (g.beds_cover(X, Y) == 0).all()
    g.lay_beds(lambda X, Y: np.hypot(X, Y) - 5.0, 8.0)
    beds = g.in_beds(X, Y)
    assert beds[(house > 0.5) & (house < 6.0)].all() and not beds[house > 10.0].any()
    edge = beds[(house > 7.0) & (house < 9.0)]
    assert 0.1 < edge.mean() < 0.9  # the edge wanders
    assert (g.cover(X, Y)[beds] == realsite.COVER.index("bare")).all()
    m = g.beds_cover(X, Y)
    assert m.min() == 0.0 and m.max() == 1.0 and ((m > 0) & (m < 1)).any()  # a soft edge, for the shader
    # on a pad narrower than the beds, they keep inside it
    g.lay_bare(lambda X, Y: np.abs(X) - 9.0)  # a strip 18 m wide
    beds = g.in_beds(X, Y)
    assert beds.any() and not beds[np.abs(X) + realsite.ragged(X, Y, 1.5) > 9.0 - g.BEDS_INSET + 0.05].any()


def test_the_house_garden_is_laid_in_gravel_beds(spec, house):
    """The owner's direction: a denser garden, gravel between the drifts."""
    beds = spec.site.terrain.beds
    assert beds is not None and 20 * 0.3048 <= float(beds.out) * 0.0254 <= 30 * 0.3048
    gravel = spec.types.materials[beds.ground]
    assert gravel.texture and "gravel" in (gravel.texture.polyhaven or "")
    assert house["site"]["terrain"]["beds"] == {"out_m": pytest.approx(float(beds.out) * 0.0254), "ground": gravel.unreal}
    garden = [p for p in spec.site.planting if p.garden]
    # every garden planting fits in the beds
    assert all(float(p.far) <= float(beds.out) for p in garden)
    # the bigger plants are placed first and the rosettes fill round them
    assert garden[0].native == "hesperoyucca_whipplei" and garden[-1].native == "sedum_spathulifolium"
