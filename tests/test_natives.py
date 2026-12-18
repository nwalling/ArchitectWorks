"""Big Sur's native plants, modelled here: the catalogue, the models' field
marks, and how a garden is planted."""

import ast
import importlib.util
import typing

import numpy as np
import pytest

from architectworks import assets, natives
from architectworks.spec import load_spec
from architectworks.spec.model import NativePlant, SitePlanting
from tests.conftest import ROOT

HOUSE = ROOT / "projects" / "example-house" / "house.yaml"
SCRIPT = ROOT / "blendgen" / "nativeplants.py"


def builder_ids() -> set[str]:
    """nativeplants.PLANTS's keys, read without bpy."""
    for node in ast.parse(SCRIPT.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PLANTS" for t in node.targets):
            return {k.value for k in node.value.keys}
    return set()


def test_the_catalogue_the_spec_and_the_builder_agree():
    assert set(typing.get_args(NativePlant)) == set(natives.NATIVES) == builder_ids()
    assert natives.blend_path(ROOT / "assets", "sedum_spathulifolium").name == f"sedum_spathulifolium_v{natives.VERSION}.blend"


def test_a_planting_names_one_model():
    ok = SitePlanting(native="dudleya_farinosa", count=3, near="2'-0\"", far="20'-0\"", drift="6'-0\"", garden=True)
    assert ok.model == "dudleya_farinosa" and ok.garden
    assert SitePlanting(polyhaven="shrub_01", count=3, near="2'-0\"", far="20'-0\"").model == "shrub_01"
    for bad in ({}, {"polyhaven": "shrub_01", "native": "dudleya_farinosa"}, {"native": "agave_americana"}):
        with pytest.raises(ValueError):
            SitePlanting(count=3, near="2'-0\"", far="20'-0\"", **bad)


def test_the_house_garden_is_big_sur_natives_mostly_succulents():
    """The owner's direction: plants local to Big Sur, heavy on succulents.
    Everything planted in the beds round the house is a native, and most of
    it a succulent."""
    spec = load_spec(HOUSE)
    garden = [p for p in spec.site.planting if p.garden]
    assert garden and all(p.native for p in garden)
    succulent = sum(p.count for p in garden if p.native.split("_")[0] in ("dudleya", "sedum", "hesperoyucca"))
    assert succulent > 0.75 * sum(p.count for p in garden)
    assert assets.wanted(spec)["natives"] == sorted(natives.NATIVES)
    assert all(p.polyhaven for p in spec.site.planting if not p.native)


@pytest.fixture(scope="module")
def nativeplants():
    if importlib.util.find_spec("bpy") is None:
        pytest.skip("needs bpy")
    spec_ = importlib.util.spec_from_file_location("aw_nativeplants_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    return mod


def extent(ob) -> tuple[np.ndarray, np.ndarray]:
    co = np.array([v.co[:] for v in ob.data.vertices])
    return co.min(0), co.max(0)


def tris(ob) -> int:
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


# (widest variant across, lowest and highest variant tops), metres, from
# the field guides: bluff lettuce clumps to 30 cm, a stalk to 25 cm; sea
# lettuce clumps to 60 cm, rosettes under 10 cm tall; a yucca ball 1 to 1.6
# m across, 0.5 to 0.8 m tall, a spent stalk 2 to 4 m; stonecrop mats to 30
# cm, 2 cm tall; buckwheat mounds to 60 cm, heads to 35 cm
FIELD_MARKS = {
    "dudleya_farinosa": ((0.15, 0.40), (0.02, 0.30)),
    "dudleya_caespitosa": ((0.30, 0.65), (0.05, 0.12)),
    "hesperoyucca_whipplei": ((1.0, 1.8), (0.45, 4.0)),
    "sedum_spathulifolium": ((0.12, 0.32), (0.008, 0.03)),
    "eriogonum_latifolium": ((0.35, 0.65), (0.18, 0.40)),
}


@pytest.mark.parametrize("mid", sorted(FIELD_MARKS))
def test_native_models_by_their_field_marks(nativeplants, mid):
    """Each native as Poly Haven ships a model: ID_LOD0 and ID_LOD1
    collections of variants standing at the origin, one material with packed
    colour, roughness and normal pictures named by role; the sizes are the
    field guides'; the coarse level is the same plant, lighter."""
    fine, coarse = nativeplants.build(mid)
    assert (fine.name, coarse.name) == (f"{mid}_LOD0", f"{mid}_LOD1")
    assert fine.get("aw_kind") == coarse.get("aw_kind") == "shrub" and fine.get("aw_budget") > 0
    F = sorted(fine.objects, key=lambda o: o.name)
    C = sorted(coarse.objects, key=lambda o: o.name)
    assert len(F) == len(C) >= 4
    mats = {s.material for o in F + C for s in o.material_slots}
    assert len(mats) == 1
    (mat,) = mats
    imgs = {n.image.name: n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"}
    assert sorted(imgs) == sorted(f"{mid}_{r}" for r in ("diff", "nor", "rough"))
    assert all(img.packed_file is not None for img in imgs.values())
    (w_lo, w_hi), (h_lo, h_hi) = FIELD_MARKS[mid]
    widths, tops = [], []
    for f, c in zip(F, C):
        lo, hi = extent(f)
        lo2, hi2 = extent(c)
        widths.append(max(hi[:2] - lo[:2]))
        tops.append(hi[2])
        # standing at the origin, on the ground
        assert abs((lo[0] + hi[0]) / 2) < 0.6 * widths[-1] and abs((lo[1] + hi[1]) / 2) < 0.6 * widths[-1]
        assert -0.06 < lo[2] < 0.02
        # the same plant, leaf for leaf, in fewer faces
        assert np.allclose(hi2[:2] - lo2[:2], hi[:2] - lo[:2], rtol=0.12, atol=0.01) and hi2[2] == pytest.approx(hi[2], rel=0.3, abs=0.01)
        assert tris(c) < 0.6 * tris(f)
    assert w_lo <= max(widths) <= w_hi
    assert h_lo <= min(tops) and max(tops) <= h_hi


def test_yucca_spent_stalks(nativeplants):
    """Late August: some chaparral yuccas hold up the dry stalk of the
    spring's bloom, 2 to 4 m; the rest are a ball of spines under a metre."""
    fine, _ = nativeplants.build("hesperoyucca_whipplei")
    tops = sorted(extent(o)[1][2] for o in fine.objects)
    assert sum(t > 2.0 for t in tops) >= 1 and sum(t < 1.0 for t in tops) >= 2


@pytest.fixture(scope="module")
def landscape():
    if importlib.util.find_spec("bpy") is None:
        pytest.skip("needs bpy")
    spec_ = importlib.util.spec_from_file_location("aw_landscape_natives_test", ROOT / "blendgen" / "landscape.py")
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def terrain(landscape):
    from architectworks.resolve import resolve

    site = resolve(load_spec(HOUSE))["site"]
    t = {**site["terrain"], "source": "invented", "relief_m": 0.0, "wavelength_m": 40.0, "fall": [1.0, 0.0], "grade": 0.0, "hills_m": 0.0}
    T = landscape.Terrain({**site, "terrain": t})
    # a bare pad round the house, 25 m across the middle
    T.bare = lambda X, Y: np.hypot(np.asarray(X) - T.cx, np.asarray(Y) - T.cy) < 25.0
    return T


@pytest.fixture(autouse=True)
def fresh_garden(request):
    """Each test plants its own garden (scatter keeps the garden's plants
    on the terrain, so the plantings of one build keep clear of each other)."""
    if "terrain" in request.fixturenames:
        T = request.getfixturevalue("terrain")
        T.garden = None
        for k in ("has_beds", "in_beds"):
            T.__dict__.pop(k, None)


def test_only_a_garden_grows_on_the_bare_pad(landscape, terrain):
    T = terrain
    bed = {"count": 150, "near_m": 0.6, "far_m": 8.0, "spacing_m": 0.3}
    wild = landscape.scatter(T, bed, 1)
    garden = landscape.scatter(T, dict(bed, garden=True), 1)
    on_pad = lambda p: T.bare(p[:, 0], p[:, 1])
    assert len(garden) == 150 and on_pad(garden).all()
    assert not on_pad(wild).any()


def test_drifts_gather_plants_with_open_ground_between(landscape, terrain):
    """A drift planting fills a few patches about ``drift_m`` across; an
    even one spreads over the whole band."""
    T = terrain
    bed = {"count": 160, "near_m": 0.6, "far_m": 10.0, "spacing_m": 0.3, "garden": True}
    even = landscape.scatter(T, bed, 2)
    drifts = landscape.scatter(T, dict(bed, drift_m=2.0), 2)
    assert len(even) == len(drifts) == 160

    def nearest(p):
        d = np.hypot(*(p[:, None, :] - p[None, :, :]).transpose(2, 0, 1)) + np.eye(len(p)) * 1e9
        return np.median(d.min(1))

    def cells(p, size=2.0):
        return len({(int(x // size), int(y // size)) for x, y in p})

    assert nearest(drifts) < 0.7 * nearest(even)
    assert cells(drifts) < 0.6 * cells(even)
    d = landscape._seg_distance(drifts[:, 0], drifts[:, 1], T.site["outline"])
    assert d.min() >= 0.6 and d.max() <= 10.0


def test_low_plants_do_not_block_a_view(landscape, terrain):
    """Succulents and mats stand in a camera's line of sight without hiding
    the house; spaced plants that are not low still keep out of it."""
    T = terrain
    views = [((T.cx + 30.0, T.cy), (T.cx, T.cy), 10.0)]
    bed = {"count": 300, "near_m": 0.6, "far_m": 14.0, "spacing_m": 0.5, "garden": True}
    tall = landscape.scatter(T, bed, 3, views)
    low = landscape.scatter(T, dict(bed, low=True), 3, views)
    wedge = lambda p: landscape.in_view(p[:, 0], p[:, 1], views)
    assert not wedge(tall).any() and wedge(low).any()


def test_a_garden_in_beds_lays_its_drifts_apart_with_gravel_between(landscape, terrain):
    """With gravel beds, the garden grows only in them; each kind gathers in
    its own drifts, laid where the others' are not, and no plant grows into
    another of any kind, so gravel shows between."""
    T = terrain
    beds = lambda X, Y: (np.hypot(np.asarray(X) - T.cx, np.asarray(Y) - T.cy) < 16.0) & (landscape._seg_distance(np.asarray(X, float), np.asarray(Y, float), T.site["outline"]) > 0.3)  # noqa: E731
    T.has_beds, T.in_beds = True, beds
    kinds = [
        {"count": 120, "near_m": 0.5, "far_m": 9.0, "spacing_m": 0.7, "drift_m": 3.0},
        {"count": 300, "near_m": 0.5, "far_m": 9.0, "spacing_m": 0.3, "drift_m": 2.0},
        {"count": 300, "near_m": 0.5, "far_m": 9.0, "spacing_m": 0.3, "drift_m": 1.8},
    ]
    laid = [landscape.scatter(T, dict(k, garden=True, low=True), 10 + i) for i, k in enumerate(kinds)]
    assert all(len(p) >= 0.8 * k["count"] for p, k in zip(laid, kinds))
    for p in laid:
        assert beds(p[:, 0], p[:, 1]).all()
    reach = [landscape.Garden.reach(k["spacing_m"]) for k in kinds]
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = laid[i], laid[j]
            d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
            assert d.min() >= reach[i] + reach[j] - 1e-9
    # the drifts' middles spread out: none sits on top of another
    mids = T.garden.mids
    gap = np.hypot(mids[:, None, 0] - mids[None, :, 0], mids[:, None, 1] - mids[None, :, 1]) + np.eye(len(mids)) * 1e9
    assert np.median(gap.min(1)) > 0.8 * np.median(mids[:, 2]) * 2
    # gravel between: well under all the beds' ground is within a plant's reach
    X, Y = np.meshgrid(np.linspace(T.cx - 16, T.cx + 16, 161), np.linspace(T.cy - 16, T.cy + 16, 161))
    inside = beds(X, Y)
    near = np.zeros(X.shape, bool)
    for p, r in zip(laid, reach):
        for x, y in p:
            near |= np.hypot(X - x, Y - y) < r
    assert 0.05 < near[inside].mean() < 0.75
