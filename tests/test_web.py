"""The web build's own parts that need no Blender and no browser: colour
helpers, the sky split into sun and the rest, the words under the title,
the standpoints, and the plant recipes."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from architectworks import web  # noqa: E402
from architectworks.resolve import resolve  # noqa: E402
from architectworks.spec import load_spec  # noqa: E402
from tests.conftest import ROOT  # noqa: E402

HOUSE = ROOT / "projects" / "example-house" / "house.yaml"


@pytest.fixture(scope="module")
def spec():
    return load_spec(HOUSE)


def test_srgb_round_trip():
    x = np.linspace(0, 1, 101, dtype=np.float32)
    assert np.allclose(web.linear_to_srgb(web.srgb_to_linear(x)), x, atol=1e-5)
    assert float(web.srgb_to_linear(0.5)) == pytest.approx(0.2140, abs=1e-3)


def test_color_blend_takes_hue_and_keeps_value():
    grey = np.full((2, 2, 3), 0.5, np.float32)
    assert web.color_blend(grey, (1.0, 0.0, 0.0), 0.0) is grey
    red = web.color_blend(grey, (1.0, 0.0, 0.0), 1.0)
    assert red[0, 0, 0] == pytest.approx(0.5, abs=1e-3)  # value kept
    assert red[0, 0, 1] == pytest.approx(0.0, abs=1e-3)  # hue and saturation taken
    half = web.color_blend(grey, (1.0, 0.0, 0.0), 0.5)
    assert half[0, 0, 1] == pytest.approx(0.25, abs=1e-3)


def _sky(tmp_path, sun_el_deg=40.0, sun_bearing_deg=30.0, sun_radiance=5000.0, bg=1.0):
    """An even sky with one small, very bright sun, as an .hdr file."""
    H, W = 512, 1024
    rows = (np.arange(H) + 0.5) / H
    cols = (np.arange(W) + 0.5) / W
    el = (0.5 - rows) * np.pi
    b = (0.5 - cols) * 2 * np.pi
    E, B = np.meshgrid(el, b, indexing="ij")
    d = np.stack([np.cos(E) * np.cos(B), np.cos(E) * np.sin(B), np.sin(E)], -1)
    se, sb = np.radians(sun_el_deg), np.radians(sun_bearing_deg)
    s = np.array([np.cos(se) * np.cos(sb), np.cos(se) * np.sin(sb), np.sin(se)])
    ang = np.degrees(np.arccos(np.clip(d @ s, -1, 1)))
    img = np.full((H, W, 3), bg, np.float32)
    img[ang < 0.9] = sun_radiance
    path = tmp_path / "sky.hdr"
    cv2.imwrite(str(path), img[..., ::-1])
    d_omega = (2 * np.pi / W) * (np.pi / H) * np.cos(E)
    return path, s, float(((sun_radiance - bg) * (ang < 0.9) * d_omega).sum())


def test_sky_split_finds_and_removes_the_sun(tmp_path):
    path, sun_dir, sun_E = _sky(tmp_path)
    out = web.sky_files({"hdr": str(path), "asset": "test"}, 0.0, tmp_path / "out")
    assert np.dot(out["sun_direction"], sun_dir) > np.cos(np.radians(0.5))
    assert out["sun_irradiance_rgb"][1] == pytest.approx(sun_E, rel=0.05)
    env = cv2.imread(str(tmp_path / "out" / "sky_env.hdr"), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    assert float(env.max()) < 1.5  # no sun left in the environment light
    # an even sky of radiance 1 gives pi on a level surface
    assert out["sky_irradiance_horizontal"] == pytest.approx(np.pi, rel=0.03)
    assert (tmp_path / "out" / "sky.webp").stat().st_size > 0


def test_sky_turned_by_the_rotation(tmp_path):
    """Turning the photo by 90 degrees moves its sun 90 degrees round +Z."""
    path, sun_dir, _ = _sky(tmp_path, sun_bearing_deg=30.0)
    out = web.sky_files({"hdr": str(path)}, 90.0, tmp_path / "out")
    b = np.degrees(np.arctan2(out["sun_direction"][1], out["sun_direction"][0]))
    assert abs((b - 30.0 - 90.0 + 180) % 360 - 180) < 1.0 or abs((b - 30.0 + 90.0 + 180) % 360 - 180) < 1.0


def test_caption_for_the_site(spec):
    site = resolve(spec)["site"]  # as the web build reads it
    line, truth = web.caption(site, {"asset": "sky"}, {"oak": {"impostor": {"bearings": 8}}})
    assert line == "Big Sur, California · 25 August, 11:15 am"
    assert any("USGS elevation" in t for t in truth)
    made_up = {**site, "source": {**site["source"], "basis": "assumed"}}
    assert web.caption(made_up, None, {})[0].endswith("site invented")
    assert any("photograph" in t for t in truth)
    assert any("impostors" in t for t in truth)
    assert any("rooms are empty" in t for t in truth)
    assert web.caption(None, None, {}) == ("", truth[:1])
    furnished = web.caption(site, None, {}, {"rooms": []})[1]
    assert any("not the architect's" in t for t in furnished) and not any("empty" in t for t in furnished)


def test_wood_photographed_upright_is_laid_along_u(tmp_path, monkeypatch):
    """A quarter turn of the maps, and of the slopes in the normal map."""
    up = np.zeros((8, 8, 3), np.float32)
    up[:4] = 1.0  # bright at the top of the photo
    nor = np.zeros((8, 8, 3), np.float32)
    nor[..., 0], nor[..., 1], nor[..., 2] = 0.8, 0.6, 0.9
    photos = {"d": up, "r": up, "n": nor}
    kept = {}
    monkeypatch.setattr(web, "_read", lambda path, px: photos[path])
    monkeypatch.setattr(web, "_write_webp", lambda path, img, q=85: kept.__setitem__(path.name, np.array(img)))
    tex = {"asset": "wood", "tile_m": 1.0, "maps": {"diff": "d", "rough": "r", "nor": "n"}, "turned": True}
    web.bake_textures("M_Wood", tex, [0.5, 0.5, 0.5], tmp_path)
    colour = next(v for k, v in kept.items() if "color" in k)
    assert colour[:, 5:].mean() > colour[:, :3].mean() + 0.5 and np.allclose(colour, colour[:1])  # bands across the photo now run up it
    n = next(v for k, v in kept.items() if "nor" in k)
    assert np.allclose(n[0, 0], [0.6, 0.2, 0.9])


def test_standpoints_outside_then_in_each_room(spec):
    resolved = resolve(spec)
    cams = {"site-southwest": {"location": [30, 0, 1.7], "target": [0, 0, 2]}, "site-aerial": {"location": [30, -30, 16], "target": [0, 0, 1]}}
    views = web.viewpoints(spec, resolved, cams)
    assert [v["id"] for v in views[:2]] == ["site-southwest", "site-aerial"]
    assert views[0]["label"] == "South-west" and not views[0]["fly"]
    assert views[1]["fly"]
    # the scheme's own views of its rooms
    rooms = [v for v in views if v.get("inside")]
    assert [v["label"] for v in rooms] == [v.label for v in spec.interior.views]
    assert rooms[0]["position"] == resolved["interior"]["views"][0]["eye"]
    # with no scheme, the middle of each named room
    rooms = [v for v in web.viewpoints(spec, {**resolved, "interior": None}, cams) if v.get("inside")]
    assert rooms, "no rooms to stand in"
    for v in rooms:
        assert 1.0 < v["position"][2] < 4.0  # eye height over a floor near the datum
        assert v["target"][0] == pytest.approx(v["position"][0] + 3.0)


def test_plant_recipes_cover_every_kind():
    r = web.plant_recipes()
    assert set(r) >= {"tree", "shrub", "rock", "grass"}
    assert all(isinstance(v, int) for v in r.values())


def test_text_copy_for_hosts_that_serve_only_web_types(tmp_path):
    """Binaries go as base64 text the viewer can decode; the rest as they
    are; the build's own intermediates stay behind."""
    import base64
    import json

    web_dir, dest = tmp_path / "web", tmp_path / "copy"
    (web_dir / "plants").mkdir(parents=True)
    blob = bytes(range(256)) * 9
    (web_dir / "plants" / "oak.glb").write_bytes(blob)
    (web_dir / "terrain.bin").write_bytes(blob[:100])
    (web_dir / "sky.webp").write_bytes(b"RIFF....WEBP")
    (web_dir / "house_raw.glb").write_bytes(b"x")
    (web_dir / "blender_web.json").write_text("{}")
    (web_dir / "scene.json").write_text(json.dumps({"files": {"terrain.bin": 100}}))
    r = web.pack_as_text(web_dir, dest)
    names = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert names == ["plants/oak.glb.b64.txt", "scene.json", "sky.webp", "terrain.bin.b64.txt"] and r["files"] == 4
    assert base64.b64decode((dest / "plants" / "oak.glb.b64.txt").read_bytes()) == blob
    scene = json.loads((dest / "scene.json").read_text())
    assert ".glb" in scene["packed"] and scene["files"] == {"terrain.bin": 100}


def test_photograph_viewpoint_brings_its_angle_of_view(spec):
    resolved = resolve(spec)
    (ph,) = resolved["site"]["photos"]
    cams = {"site-southwest": {"location": [30, 0, 1.7], "target": [0, 0, 2]}, ph["name"]: {"location": [24, 15.7, 3.0], "target": [5, -7, 4], "above_ground": 1.6}}
    views = web.viewpoints(spec, resolved, cams)
    v = next(v for v in views if v["id"] == ph["name"])
    assert v["label"] == "As photographed" and v["hfov"] == ph["fov_deg"] and not v["fly"]
    assert v["roll"] == ph["roll_deg"] and "photo" not in v  # no file found, nothing to lay over
    assert "hfov" not in views[0]


def test_photograph_copied_for_the_viewpoint(spec, tmp_path):
    """With the photograph found (aw resolve notes its path), the explorer
    gets a copy of it at most 1600 px across, named for its viewpoint."""
    import cv2

    resolved = resolve(spec)
    (ph,) = resolved["site"]["photos"]
    ph["path"] = str(ROOT / "projects" / "example-house" / ph["file"])
    assert web.photo_files(resolved["site"], tmp_path) == 1
    img = cv2.imread(str(tmp_path / "photos" / f"{ph['name']}.jpg"))
    assert img is not None and img.shape[1] <= 1600
    cams = {ph["name"]: {"location": [24, 15.7, 3.0], "target": [5, -7, 4], "above_ground": 1.6}}
    (v,) = [v for v in web.viewpoints(spec, resolved, cams) if v["id"] == ph["name"]]
    assert v["photo"] == f"photos/{ph['name']}.jpg"


def test_haze_follows_the_skys_visibility(spec):
    """The explorer fades distant ground by the same law as the renders:
    3.912 / visibility, so 70 km of clear air is about 5.6e-5 per metre."""
    site = resolve(spec)["site"]
    assert site["sky"]["visibility_km"] == 70
    assert web.haze_per_m(site) == pytest.approx(3.912 / 70_000)
    assert web.haze_per_m(None) == web.HAZE_PER_M
