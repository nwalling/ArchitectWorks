"""The web explorer: everything under OUT/web that a browser loads.

Blender writes the geometry (blendgen/webexport.py: house.glb, terrain.bin,
scatter.bin, blender_web.json). This module adds the rest and ties it
together in scene.json:

    textures/   each photographed material at 1024 px as WebP, with the
                spec's tint and value baked into its colour
    sky_env.hdr the sky photo at 1k, turned to the computed sun bearing, its
                sun taken out (the explorer's sun is a light, so that it can
                cast shadows; its strength is measured from the photo)
    sky.webp    the same sky at 4k for the background, log-encoded in 8 bits
    plants/     light copies of the plant models (blendgen/webplants.py),
                cached in assets/polyhaven/web
    explorer.js the viewer (web/src), bundled; index.html beside it

Needs OpenCV and numpy (the ``sheets`` extra), and Node for bundling the
viewer and compressing the glTF files (web/package.json).
"""

from __future__ import annotations

import ast
import colorsys
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from architectworks.unreal_bundle import REPO_ROOT
from architectworks.units import to_metres

WEB_SRC = REPO_ROOT / "web"
WEBPLANTS = REPO_ROOT / "blendgen" / "webplants.py"
TEXTURE_PX = 1024
SKY_PX = 4096
ENV_PX = 1024
# the background sky is stored as log2 of radiance between these, in 8 bits
SKY_LOG_RANGE = (0.05, 32.0)


def _cv():
    try:
        import cv2
        import numpy as np
    except ImportError as err:  # pragma: no cover - depends on the install
        raise SystemExit(f"the web build needs OpenCV and numpy: pip install -e .[sheets] ({err})")
    return cv2, np


# ---- colour ----------------------------------------------------------------------


def srgb_to_linear(x):
    _, np = _cv()
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    _, np = _cv()
    x = np.clip(np.asarray(x, np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def color_blend(a, b_rgb, fac: float):
    """Blender's 'Color' mix on linear RGB: A's value with B's hue and
    saturation, faded in by ``fac``."""
    cv2, np = _cv()
    h, s, _ = colorsys.rgb_to_hsv(*map(float, b_rgb))
    if s == 0 or fac <= 0:
        return a
    hsv = cv2.cvtColor(np.ascontiguousarray(a, np.float32), cv2.COLOR_RGB2HSV)
    hsv[..., 0], hsv[..., 1] = h * 360.0, s
    return a * (1 - fac) + cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB) * fac


def _read(path: str | Path, size: int):
    """An 8-bit image as RGB floats 0-1 (as stored), resized."""
    cv2, np = _cv()
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img[..., ::-1].astype(np.float32) / 255.0


def _write_webp(path: Path, rgb, quality: int = 85) -> int:
    cv2, np = _cv()
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.clip(np.round(np.asarray(rgb) * 255.0), 0, 255).astype(np.uint8)[..., ::-1]
    cv2.imwrite(str(path), img, [cv2.IMWRITE_WEBP_QUALITY, quality])
    return path.stat().st_size


def bake_textures(name: str, tex: dict, color_srgb: list[float], dest: Path) -> dict:
    """One material's photographs, ready for the browser: the colour with
    the spec's tint and value applied as the Blender material applies them,
    then the normal (OpenGL convention), AO/roughness/metal and height maps
    as they are."""
    _, np = _cv()
    maps = tex["maps"]
    out = {}

    def turn(img):
        # wood photographed with its grain running up: a quarter turn lays it
        # along U, as blendgen/build.py's textured() does
        return np.ascontiguousarray(np.rot90(img, -1)) if tex.get("turned") else img

    if maps.get("diff"):
        lin = srgb_to_linear(turn(_read(maps["diff"], TEXTURE_PX)))
        if tex.get("tint", 0) > 0:
            lin = color_blend(lin, srgb_to_linear(color_srgb[:3]), tex["tint"])
        lin = lin * tex.get("value", 1.0)
        out["color"] = f"textures/{name}_color.webp"
        _write_webp(dest / out["color"], linear_to_srgb(lin))
    for key, role, q in (("nor", "normal", 90), ("arm", "arm", 85), ("disp", "height", 90)):
        if maps.get(key) and (key != "disp" or tex.get("relief_m")):
            out[role] = f"textures/{name}_{role}.webp"
            img = turn(_read(maps[key], TEXTURE_PX))
            if key == "nor" and tex.get("turned"):
                img = np.stack([img[..., 1], 1.0 - img[..., 0], img[..., 2]], -1)  # the slopes turn with it
            _write_webp(dest / out[role], img, q)
    return {"maps": out, "tile_m": tex["tile_m"], "relief_m": tex.get("relief_m"), "macro": bool(tex.get("macro")), "asset": tex.get("asset")}


# ---- sky -------------------------------------------------------------------------


def sky_files(sky: dict, rotation_deg: float, dest: Path) -> dict:
    """The photographed sky, turned as Blender turns it (a Mapping rotation
    of ``rotation_deg``), split into a light (the sun) and an environment
    (the rest), and a background image."""
    cv2, np = _cv()
    img = cv2.imread(sky["hdr"], cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(sky["hdr"])
    img = img[..., ::-1].astype(np.float32)  # RGB
    H, W = img.shape[:2]
    # Blender looks the photo up at (world bearing + rotation); u = 0.5 -
    # bearing / 360, so turning the image right by rotation/360 of its width
    # bakes the turn in. three.js maps equirect images the same way.
    img = np.roll(img, int(round(rotation_deg / 360.0 * W)), axis=1)
    lum = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    rows = (np.arange(H) + 0.5) / H
    elev = (0.5 - rows) * np.pi  # +pi/2 at the top row
    bearing = (0.5 - (np.arange(W) + 0.5) / W) * 2 * np.pi
    d_omega = (2 * np.pi / W) * (np.pi / H) * np.cos(elev)
    r0, c0 = np.unravel_index(np.argmax(lum), lum.shape)
    sun_el, sun_b = float(elev[r0]), float(bearing[c0])
    sun_dir = np.array([np.cos(sun_el) * np.cos(sun_b), np.cos(sun_el) * np.sin(sun_b), np.sin(sun_el)])
    # pixels within 6 degrees of the brightest: the sun is those brighter
    # than three times the sky round it (2.5-6 degrees out)
    win_r = int(np.ceil(6 / 180 * H)) + 1
    rr = np.arange(max(0, r0 - win_r), min(H, r0 + win_r + 1))
    win_c = int(np.ceil(6 / 360 * W / max(0.2, np.cos(sun_el)))) + 1
    cc = np.arange(c0 - win_c, c0 + win_c + 1) % W
    E, B = np.meshgrid(elev[rr], bearing[cc], indexing="ij")
    dirs = np.stack([np.cos(E) * np.cos(B), np.cos(E) * np.sin(B), np.sin(E)], -1)
    ang = np.degrees(np.arccos(np.clip(dirs @ sun_dir, -1, 1)))
    patch = img[np.ix_(rr, cc)]
    ring = (ang > 2.5) & (ang < 6.0)
    bg = np.median(patch[ring], 0)
    sun_px = (ang < 2.5) & (patch @ np.array([0.2126, 0.7152, 0.0722], np.float32) > 3 * float(bg @ np.array([0.2126, 0.7152, 0.0722])))
    dw = np.broadcast_to(d_omega[rr][:, None], ang.shape)
    sun_E = ((patch - bg) * sun_px[..., None] * dw[..., None]).sum((0, 1))
    # the sun's direction: the middle of its light, not its brightest pixel
    w = ((patch - bg) @ np.array([0.2126, 0.7152, 0.0722], np.float32)) * sun_px * dw
    if w.sum() > 0:
        c = (dirs * w[..., None]).sum((0, 1))
        sun_dir = c / np.linalg.norm(c)
    env = img.copy()
    sub = env[np.ix_(rr, cc)]
    sub[sun_px] = bg
    env[np.ix_(rr, cc)] = sub
    sky_up = (elev > 0)[:, None]
    sky_E = float(((env @ np.array([0.2126, 0.7152, 0.0722], np.float32)) * np.sin(np.clip(elev, 0, None))[:, None] * d_omega[:, None] * sky_up).sum())
    small = cv2.resize(env, (ENV_PX, ENV_PX // 2), interpolation=cv2.INTER_AREA)
    dest.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest / "sky_env.hdr"), small[..., ::-1].astype(np.float32))
    lo, hi = SKY_LOG_RANGE
    bgimg = cv2.resize(img, (SKY_PX, SKY_PX // 2), interpolation=cv2.INTER_AREA) if W != SKY_PX else img
    enc = (np.log2(np.clip(bgimg, lo, hi)) - np.log2(lo)) / (np.log2(hi) - np.log2(lo))
    _write_webp(dest / "sky.webp", enc, 92)
    return {
        "asset": sky.get("asset"),
        "env": "sky_env.hdr",
        "background": "sky.webp",
        "background_log2_range": [float(np.log2(lo)), float(np.log2(hi))],
        "sun_direction": [round(float(v), 5) for v in sun_dir],
        "sun_irradiance_rgb": [round(float(v), 4) for v in sun_E],
        "sun_pixels": int(sun_px.sum()),
        "sky_irradiance_horizontal": round(sky_E, 4),
        "horizon_rgb": (sky.get("sun") or {}).get("horizon_rgb"),
    }


# ---- real ground --------------------------------------------------------------------


def ground_files(ground: dict | None, detail_path: str | None, dest: Path, beds_material: str | None = None) -> dict | None:
    """The aerial photographs Blender laid on the plan, as WebP, and how
    bright the close-up ground texture is on average (the explorer lays the
    texture's light and dark over the photograph, as Blender does); with
    gravel beds, their mask and the gravel's material."""
    if not ground or not ground.get("textures"):
        return None
    cv2, np = _cv()
    out = {"sea_z": ground.get("sea_z"), "source": ground.get("source")}
    for key, g in ground["textures"].items():
        img = cv2.imread(g["file"], cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(g["file"])
        rel = f"textures/ground_{key}.webp"
        (dest / "textures").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest / rel), img, [cv2.IMWRITE_WEBP_QUALITY, 82])
        out[key] = {"file": rel, "box": g["box"]}
    if "beds" in out:
        out["beds"]["material"] = beds_material
    lum = 0.2
    if detail_path:
        small = _read(detail_path, 64)
        lum = float((srgb_to_linear(small) @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean())
    out["detail_lum"] = round(lum, 4)
    return out


# ---- plants ----------------------------------------------------------------------


def python_for_blender() -> list[str]:
    import importlib.util

    if importlib.util.find_spec("bpy") is not None:
        return [sys.executable]
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        raise SystemExit("No Blender found: install the bpy wheel (pip install -e .[blender]) or set BLENDER.")
    return [blender, "--background", "--factory-startup", "--python"]


def plant_recipes() -> dict:
    """webplants.RECIPE, read without importing it (it needs bpy): a number
    per kind of plant, bumped when what the script makes for it changes."""
    for node_ in ast.parse(WEBPLANTS.read_text(encoding="utf-8")).body:
        if isinstance(node_, ast.Assign) and any(getattr(t, "id", None) == "RECIPE" for t in node_.targets):
            return ast.literal_eval(node_.value)
    return {}


def plant_files(planting: list[dict], models: dict, dest: Path, cache: Path, log=print) -> dict:
    """The site's plant models, light enough for a browser; made once per
    model (and per version of the script) into ``cache``."""
    out = {}
    recipes = plant_recipes()
    for p in planting:
        mid = p["model"]
        if mid in out or mid not in models:
            continue
        controls = p.get("controls") or {}
        cdir = cache / mid
        made = json.loads((cdir / f"{mid}.json").read_text()) if (cdir / f"{mid}.json").exists() else {}
        stamp = {"recipe": recipes.get(mid, recipes.get(made.get("kind"))), "controls": controls, "blend": Path(models[mid]).name}
        stamp_path = cdir / "stamp.json"
        if not (made and stamp_path.exists() and json.loads(stamp_path.read_text()) == stamp):
            log(f"  web: slimming {mid} for the browser")
            cdir.mkdir(parents=True, exist_ok=True)
            cmd = python_for_blender()
            if len(cmd) > 1:
                cmd += [str(WEBPLANTS), "--"]
            else:
                cmd += [str(WEBPLANTS)]
            cmd += [models[mid], mid, str(cdir), "--controls", json.dumps(controls)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not (cdir / f"{mid}.json").exists():
                log(proc.stdout[-2000:] + proc.stderr[-2000:])
                raise SystemExit(f"could not make the web copy of {mid}")
            made = json.loads((cdir / f"{mid}.json").read_text())
            stamp["recipe"] = recipes.get(mid, recipes.get(made.get("kind")))
            stamp_path.write_text(json.dumps(stamp))
        meta = json.loads((cdir / f"{mid}.json").read_text())
        (dest / "plants").mkdir(parents=True, exist_ok=True)
        files = [meta["glb"]] + ([meta["impostor"]["color"], meta["impostor"]["normal"]] if meta.get("impostor") else [])
        for f in files:
            shutil.copy2(cdir / f, dest / "plants" / f)
        meta["glb"] = f"plants/{meta['glb']}"
        if meta.get("impostor"):
            meta["impostor"]["color"] = f"plants/{meta['impostor']['color']}"
            meta["impostor"]["normal"] = f"plants/{meta['impostor']['normal']}"
        out[mid] = meta
    return out


# ---- node tools ------------------------------------------------------------------


def node() -> str | None:
    found = os.environ.get("NODE") or shutil.which("node")
    if found:
        return found
    for guess in ("/opt/node22/bin/node", "/usr/local/bin/node"):
        if os.path.exists(guess):
            return guess
    return None


def gltf_quantize(path: Path, pattern: str | None = None, log=print) -> bool:
    """Store vertex attributes as small integers (KHR_mesh_quantization:
    three.js reads it with no decoder). In place; False if the tool is
    missing."""
    cli = WEB_SRC / "node_modules" / "@gltf-transform" / "cli" / "bin" / "cli.js"
    nd = node()
    if nd is None or not cli.exists():
        log("  web: gltf-transform not installed (cd web && npm install); files left uncompressed")
        return False
    tmp = path.with_suffix(".q.glb")
    cmd = [nd, str(cli), "quantize", str(path), str(tmp)]
    if pattern:
        cmd += ["--pattern", pattern]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not tmp.exists():
        log(f"  web: quantize failed for {path.name}: {proc.stderr[-500:]}")
        return False
    tmp.replace(path)
    return True


def bundle_viewer(dest: Path, log=print) -> None:
    """web/src -> dest/explorer.js (esbuild), and the page beside it."""
    nd = node()
    esbuild = WEB_SRC / "node_modules" / "esbuild" / "bin" / "esbuild"
    if nd is None or not esbuild.exists():
        raise SystemExit("the web build needs Node and the viewer's packages: cd web && npm install")
    env = dict(os.environ, PATH=os.path.dirname(nd) + os.pathsep + os.environ.get("PATH", ""))
    # npm swaps the launcher for the platform's native binary where it can
    run = [str(esbuild)] if esbuild.read_bytes()[:4] == b"\x7fELF" or os.name == "nt" else [nd, str(esbuild)]
    proc = subprocess.run([*run, "src/explorer.js", "--bundle", "--minify", "--format=esm", "--target=es2020", f"--outfile={dest.resolve() / 'explorer.js'}"], cwd=WEB_SRC, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise SystemExit(f"bundling the viewer failed:\n{proc.stderr[-2000:]}")
    shutil.copy2(WEB_SRC / "index.html", dest / "index.html")


# ---- viewpoints ------------------------------------------------------------------

OUTSIDE = {"site-southwest": "South-west", "site-northwest": "North-west approach", "site-ocean": "Toward the Pacific", "site-aerial": "From the air", "site-garden": "In the garden"}


def viewpoints(spec, resolved: dict, cameras: dict) -> list[dict]:
    """The site cameras the renders use, then the spec's indoor views; if it
    has none, a standpoint in each named room: the middle of its parts in
    plan, eye height above its floor."""
    _, np = _cv()
    photos = {ph["name"]: ph for ph in (resolved.get("site") or {}).get("photos") or []}
    views = []
    for k, v in cameras.items():
        view = {"id": k, "label": OUTSIDE.get(k, k), "position": v["location"], "target": v["target"], "fly": v.get("above_ground", v["location"][2]) > 5}
        if k in photos:
            # where the photograph was taken, with its angle of view across;
            # the photograph itself, to lay over the view (photo_files)
            ph = photos[k]
            view.update(label="As photographed", hfov=ph["fov_deg"], roll=ph["roll_deg"])
            if ph.get("path"):
                view["photo"] = f"photos/{k}.jpg"
        views.append(view)
    indoors = (resolved.get("interior") or {}).get("views") or []
    if indoors:
        return views + [{"id": v["id"], "label": v["label"], "position": v["eye"], "target": v["target"], "inside": True} for v in indoors]
    verts = {c["name"]: np.asarray(c["mesh"]["verts"], float) for c in resolved["components"]}
    parts = defaultdict(list)
    for p in resolved["placements"]:
        m = np.asarray(p["matrix"], float)
        parts[p["element"]].append(verts[p["component"]] @ m[:3, :3].T + m[:3, 3])
    datum = spec.levels[spec.datum].elev
    for el in spec.elements:
        name, floor = getattr(el, "name", None), getattr(el, "floor", None)
        if not name or floor not in spec.levels or el.id not in parts:
            continue
        if len(parts[el.id]) < 10 and "room" not in name.lower():
            continue  # rooms, not single walls or beams
        pts = np.concatenate(parts[el.id])
        c = (pts[:, :2].min(0) + pts[:, :2].max(0)) / 2
        z = to_metres(spec.levels[floor].elev - datum) + 1.6
        label = name.split(" (")[0].split(",")[0].replace(" wall", "").strip()
        views.append({"id": el.id, "label": label, "position": [float(c[0]), float(c[1]), z], "target": [float(c[0]) + 3.0, float(c[1]), z - 0.2], "inside": True})
    return views


# ---- words -------------------------------------------------------------------------

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


HAZE_PER_M = 1.5e-4  # as blendgen/landscape.py's HAZE: the renders and the explorer fade alike


def photo_files(site: dict | None, dest: Path, width: int = 1600) -> int:
    """The site's photographs, as JPEGs at most ``width`` across, for the
    explorer to lay over the view from where each was taken."""
    cv2, _ = _cv()
    n = 0
    for ph in (site or {}).get("photos") or []:
        if not ph.get("path"):
            continue
        img = cv2.imread(ph["path"], cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if w > width:
            img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        (dest / "photos").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest / "photos" / f"{ph['name']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        n += 1
    return n


def haze_per_m(site: dict | None) -> float:
    """As blendgen/landscape.py's haze_per_m: extinction for the sky's
    visibility (3.912 / range), so the renders and the explorer fade alike."""
    km = ((site or {}).get("sky") or {}).get("visibility_km")
    return 3.912 / (km * 1000.0) if km else HAZE_PER_M


def caption(site: dict | None, sky: dict | None, plants: dict, interior: dict | None = None) -> tuple[str, list[str]]:
    """A line under the title, and what is drawn and what is not."""
    truth = ["The house is modelled from the drawings. Long-press (or click and hold) any part to see the sheet it came from; parts marked assumed are not on the drawings."]
    if not site:
        return "", truth
    loc = site.get("location") or {}
    place = (loc.get("note") or "").split(" (")[0].split(";")[0].strip()
    sun = site.get("sun") or {}
    when = ""
    if sun.get("date"):
        y, mo, d = (int(v) for v in sun["date"].split("-"))
        hh, mm = (int(v) for v in sun.get("time", "12:00").split(":"))
        when = f"{d} {MONTHS[mo - 1]}, {(hh - 1) % 12 + 1}:{mm:02d} {'am' if hh < 12 else 'pm'}"
    src = site.get("source") or {}
    invented = src.get("basis") == "assumed"
    parts = [p for p in (place, when, "site invented" if invented else "") if p]
    if src.get("note"):
        note = src["note"].split(". Textures")[0].rstrip(".")
        truth.append(note[0].upper() + note[1:] + ".")
    if sky:
        truth.append(f"The sky is a photograph, turned so that its sun stands where the real sun would{' at ' + when if when else ''}; the shadows are cast by that sun.")
    if any(m.get("impostor") for m in plants.values()):
        truth.append("Past a few metres, plants are cut-out cards (impostors), and up close they are lighter versions of the models in the Blender renders, to keep the browser quick.")
    if interior:
        truth.append("The furniture, the lamps, the tiled floor and what each room is for are a decorating scheme, not the architect's: no sheet shows them, and the floor plan that would (with its kitchen, bathrooms and stair) is missing.")
    else:
        truth.append("The rooms are empty: the drawings show no furniture.")
    truth.append("The glass doors let you walk through, as if open.")
    return " · ".join(parts), truth


# ---- for hosts that serve only web file types ---------------------------------------

TEXT_PACKED = (".glb", ".bin", ".hdr")  # binaries some static hosts will not serve
INTERMEDIATE = ("blender_web.json", "house_raw.glb")  # the build's, not the viewer's


def pack_as_text(web: Path, dest: Path) -> dict:
    """A copy of the explorer in ``web`` for a host that serves only web file
    types (pages, scripts, JSON, images, text): each .glb, .bin and .hdr goes
    as base64 text beside the rest (NAME.b64.txt), and scene.json says so,
    so the viewer decodes them as it fetches. A third larger before the
    host's own compression, which takes most of that back."""
    import base64
    import shutil

    if dest.exists():
        shutil.rmtree(dest)
    n, size = 0, 0
    for src in sorted(web.rglob("*")):
        rel = src.relative_to(web)
        if src.is_dir() or rel.as_posix() in INTERMEDIATE:
            continue
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix in TEXT_PACKED:
            out = out.with_name(out.name + ".b64.txt")
            out.write_bytes(base64.b64encode(src.read_bytes()))
        elif rel.as_posix() == "scene.json":
            scene = json.loads(src.read_text(encoding="utf-8"))
            scene["packed"] = list(TEXT_PACKED)
            out.write_text(json.dumps(scene, separators=(",", ":")), encoding="utf-8")
        else:
            shutil.copyfile(src, out)
        n += 1
        size += out.stat().st_size
    return {"files": n, "bytes": size}


# ---- all of it -------------------------------------------------------------------


def write_web(spec, resolved: dict, assets: dict | None, web: Path, cache: Path, log=print) -> dict:
    """After Blender has written its part into ``web``: everything else."""
    bw = json.loads((web / "blender_web.json").read_text(encoding="utf-8"))
    tex_for = (assets or {}).get("materials", {})
    materials = {}
    for name, m in resolved["materials"].items():
        if name == "M_AW_Marker":
            continue
        entry = {k: m.get(k) for k in ("metallic", "roughness", "transmission", "ior", "translucent")}
        if m.get("glow"):
            entry["glow"] = m["glow"]
        entry["color"] = m["color"]  # sRGB, with opacity
        if name in tex_for:
            entry["texture"] = bake_textures(name, tex_for[name], m["color"], web)
        materials[name] = entry
    log(f"  web: {sum('texture' in m for m in materials.values())} textured materials of {len(materials)}")
    raw = web / "house_raw.glb"
    if raw.exists():  # from Blender; kept so that the web build can be redone
        shutil.copy2(raw, web / "house.glb")
    gltf_quantize(web / "house.glb", "^(POSITION|NORMAL)$", log)  # UVs are in metres: leave them as floats
    sky = None
    if assets and assets.get("sky") and bw.get("sky", {}) and bw["sky"].get("kind") == "hdri":
        sky = sky_files(assets["sky"], bw["sky"]["rotation_deg"], web)
        log(f"  web: sky {sky['asset']}: sun {sky['sun_pixels']} px, irradiance {sky['sun_irradiance_rgb']} (sky {sky['sky_irradiance_horizontal']})")
    plants = {}
    site = resolved.get("site")
    if site and assets and assets.get("models"):
        plants = plant_files([*site["planting"], *site.get("roof_planting", [])], assets["models"], web, cache, log)
    if photo_files(site, web):
        log(f"  web: {len(site['photos'])} site photograph(s), to lay over their viewpoints")
        for meta in plants.values():
            gltf_quantize(web / meta["glb"], None, log)
            meta["bytes"] = (web / meta["glb"]).stat().st_size
    bundle_viewer(web, log)
    gmat = ((site or {}).get("terrain") or {}).get("ground")
    beds = ((site or {}).get("terrain") or {}).get("beds") or {}
    ground = ground_files(bw.get("ground"), ((tex_for.get(gmat) or {}).get("maps") or {}).get("diff"), web, beds.get("ground"))
    scene = {
        "format": "architectworks-web",
        "version": 1,
        "building": resolved["building"],
        "generator": resolved["generator"],
        "house": bw["house"],
        "terrain": bw.get("terrain"),
        "scatter": bw.get("scatter"),
        "scatter_fields": bw.get("scatter_fields"),
        "materials": materials,
        "plants": plants,
        "planting": [{k: p.get(k) for k in ("model", "source", "count", "near_m", "far_m", "note")} for p in (site or {}).get("planting", [])],
        "sky": sky,
        "sun": (site or {}).get("sun"),
        "haze": {"rgb": (sky or {}).get("horizon_rgb") or [0.62, 0.68, 0.75], "density": haze_per_m(site), "law": "exp"},
        "site": {k: (site or {}).get(k) for k in ("location", "true_north_deg", "north", "grade_m", "source")},
        "viewpoints": viewpoints(spec, resolved, bw.get("cameras", {})),
        "ground": ground,
        "interior": {k: resolved["interior"][k] for k in ("lamps",)} | {"exposure": spec.interior.exposure} if resolved.get("interior") else None,
        "credits": "Textures, plant models and sky from Poly Haven (polyhaven.com), CC0."
        + (" Ground and sea: USGS 3DEP elevation and NAIP aerial photographs (The National Map), public domain." if ground else ""),
    }
    scene["caption"], scene["truth"] = caption(site, sky, plants, resolved.get("interior"))
    # what the explorer fetches before its first frame, for its progress bar
    lazy = {m["glb"] for m in plants.values() if m.get("kind") == "tree"}
    scene["files"] = {
        str(p.relative_to(web)): p.stat().st_size
        for p in sorted(web.rglob("*"))
        if p.is_file() and p.name not in ("index.html", "explorer.js", "scene.json", "blender_web.json", "house_raw.glb") and str(p.relative_to(web)) not in lazy
    }
    (web / "scene.json").write_text(json.dumps(scene, indent=1) + "\n", encoding="utf-8")
    files = sorted(p for p in web.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    log(f"  web: {len(files)} files, {total / 1e6:.1f} MB in {web}")
    return {"files": len(files), "bytes": total, "largest": sorted(((p.stat().st_size, str(p.relative_to(web))) for p in files), reverse=True)[:5]}
