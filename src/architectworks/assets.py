"""Textures and plant models from Poly Haven (CC0), fetched on demand.

Asset files are large, so they are not committed: ``aw assets`` downloads
what the spec names into ``assets/polyhaven`` (git-ignored), checks every
file against the md5 Poly Haven publishes, and writes ``index.json`` there
for the Blender stage to read. Anything missing falls back to the plain or
procedural materials.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

from architectworks.spec.model import BuildingSpec

API = "https://api.polyhaven.com"
USER_AGENT = "ArchitectWorks-asset-fetch/0.1"
# Poly Haven map name -> our short name. "arm" packs ambient occlusion,
# roughness and metalness in R, G, B: glTF's occlusion-roughness-metallic
# layout, so the web export can use it as it is.
TEXTURE_MAPS = {"Diffuse": "diff", "nor_gl": "nor", "Rough": "rough", "arm": "arm"}
RELIEF_MAP = ("Displacement", "disp")
MODEL_RESOLUTION = "1k"
WEB_HDRI_RESOLUTION = "1k"


def wanted(spec: BuildingSpec) -> dict[str, list]:
    mats = [m for m in spec.types.materials.values() if m.texture]
    textures = sorted({(m.texture.polyhaven, m.texture.resolution) for m in mats if m.texture.polyhaven})
    generated = sorted({(m.texture.generated, m.texture.resolution) for m in mats if m.texture.generated})
    relief = sorted({m.texture.asset for m in mats if m.texture.relief is not None})
    roof_plants = [p for el in spec.elements if getattr(el, "living", None) for p in el.living.plants]
    indoors = [p for room in spec.interior.rooms for p in room.plants] if spec.interior else []
    planted = [*spec.site.planting, *roof_plants, *indoors] if spec.site else []
    models = sorted({p.polyhaven for p in planted if p.polyhaven})
    natives = sorted({p.native for p in planted if p.native})
    hdris = sorted({(spec.site.sky.hdri, spec.site.sky.resolution)}) if spec.site and spec.site.sky else []
    return {"textures": textures, "generated": generated, "relief": relief, "models": models, "natives": natives, "hdris": hdris}


def hdri_sun(path: Path) -> dict[str, float] | None:
    """Where the sun is in an equirectangular HDRI: the centroid of its
    brightest pixels. ``u``/``v`` are image coordinates (v up); ``angle_deg``
    is the direction it lights from in Blender's world with the default
    Environment Texture mapping (counter-clockwise from +X, Cycles maps
    u = 0.5 - angle / 360); ``elevation_deg`` its height. None if OpenCV
    can't read the file."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        return None
    lum = img.astype(np.float64) @ np.array([0.0722, 0.7152, 0.2126])  # BGR
    h, w = lum.shape
    peak = lum.max()
    ys, xs = np.nonzero(lum >= peak * 0.5)
    wts = lum[ys, xs]
    # the sun can straddle the seam: average the columns as angles
    ang = (xs + 0.5) / w * 2 * np.pi
    a = np.arctan2((np.sin(ang) * wts).sum(), (np.cos(ang) * wts).sum())
    u = float((a / (2 * np.pi)) % 1.0)
    v = float(1.0 - ((ys + 0.5) * wts).sum() / wts.sum() / h)
    angle = (0.5 - u) * 360.0
    # the sky's colour just above the horizon, all the way round: what
    # distant ground fades toward through the air
    rows = slice(int(h * (0.5 - 8 / 180)), int(h * (0.5 - 2 / 180)))
    horizon = img[rows].reshape(-1, 3).astype(np.float64)
    horizon = horizon[horizon.sum(1) <= np.percentile(horizon.sum(1), 98)].mean(0)[::-1]
    return {
        "u": u,
        "v": v,
        "angle_deg": float((angle + 180.0) % 360.0 - 180.0),
        "elevation_deg": (v - 0.5) * 180.0,
        "peak": float(peak),
        "pixels": int(len(xs)),
        "horizon_rgb": [round(float(c), 5) for c in horizon],
    }


def _get_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, md5: str, dest: Path, log) -> int:
    if dest.exists() and _md5(dest) == md5:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    got = _md5(tmp)
    if got != md5:
        tmp.unlink()
        raise IOError(f"{url}: md5 {got} does not match the published {md5}")
    tmp.replace(dest)
    log(f"    {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest.stat().st_size


def fetch(spec: BuildingSpec, root: Path, log=print) -> dict[str, Any]:
    """Download everything the spec names; return (and write) the index."""
    want = wanted(spec)
    index: dict[str, Any] = {"source": "polyhaven.com (CC0)", "textures": {}, "models": {}}
    total = 0
    for asset, res in want["textures"]:
        info = _get_json(f"{API}/info/{asset}")
        files = _get_json(f"{API}/files/{asset}")
        entry = {"dimensions_mm": info.get("dimensions"), "resolution": res, "maps": {}}
        log(f"  texture {asset} ({res})")
        maps = dict(TEXTURE_MAPS)
        if asset in want["relief"]:
            maps[RELIEF_MAP[0]] = RELIEF_MAP[1]
        for key, short in maps.items():
            if key not in files:
                continue
            f = files[key][res]["jpg"]
            dest = root / "textures" / asset / f"{asset}_{short}_{res}.jpg"
            total += _download(f["url"], f["md5"], dest, log)
            entry["maps"][short] = str(dest.relative_to(root))
        index["textures"][asset] = entry
    from architectworks import texgen

    for asset, res in want["generated"]:
        index["textures"][asset] = texgen.write(asset, root, res, log)
    index["hdris"] = {}
    for asset, res in want["hdris"]:
        files = _get_json(f"{API}/files/{asset}")
        log(f"  sky {asset} ({res}, and {WEB_HDRI_RESOLUTION} for the web)")
        entry = {}
        for key, r in (("hdr", res), ("web", WEB_HDRI_RESOLUTION)):
            f = files["hdri"][r]["hdr"]
            dest = root / "hdris" / asset / f"{asset}_{r}.hdr"
            total += _download(f["url"], f["md5"], dest, log)
            entry[key] = str(dest.relative_to(root))
        entry["sun"] = hdri_sun(root / entry["hdr"])
        index["hdris"][asset] = entry
    for asset in want["models"]:
        files = _get_json(f"{API}/files/{asset}")
        b = files["blend"][MODEL_RESOLUTION]["blend"]
        log(f"  model {asset} ({MODEL_RESOLUTION})")
        dest = root / "models" / asset / f"{asset}_{MODEL_RESOLUTION}.blend"
        total += _download(b["url"], b["md5"], dest, log)
        for rel, f in b.get("include", {}).items():
            total += _download(f["url"], f["md5"], dest.parent / rel, log)
        index["models"][asset] = {"blend": str(dest.relative_to(root))}
    if want["natives"]:
        from architectworks import natives

        for mid in want["natives"]:
            index["models"][mid] = natives.write(mid, root, log)
    site = spec.site
    if site is not None and site.terrain.source == "usgs":
        from architectworks import realsite
        from architectworks.units import to_metres

        log(f"  site ground round {site.location.latitude:.5f}, {site.location.longitude:.5f} (USGS)")
        index["site"] = realsite.fetch(site.location.latitude, site.location.longitude, round(to_metres(site.terrain.extent), 1), root.parent, log)
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    index["downloaded_bytes"] = total
    return index


def resolved_assets(spec: BuildingSpec, root: Path) -> dict[str, Any] | None:
    """What the Blender stage needs: per material the texture maps and their
    real-world tile size, per plant (downloaded or modelled here) the .blend
    file. None if nothing is
    fetched yet."""
    idx_path = root / "index.json"
    if not idx_path.exists():
        return None
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    from architectworks.units import to_metres

    mats = {}
    for m in spec.types.materials.values():
        t = m.texture
        if t is None or t.asset not in idx["textures"]:
            continue
        e = idx["textures"][t.asset]
        maps = {k: str((root / v).resolve()) for k, v in e["maps"].items() if (root / v).exists()}
        if "diff" not in maps:
            continue
        dims = e.get("dimensions_mm") or [1000, 1000]
        tile = to_metres(t.tile) if t.tile is not None else float(dims[0]) / 1000.0
        relief = to_metres(t.relief) if t.relief is not None else None
        mats[m.unreal] = {"asset": t.asset, "maps": maps, "tile_m": tile, "tint": t.tint, "value": t.value, "macro": t.macro, "relief_m": relief, **({"turned": True} if t.grain == "v" else {})}
    models = {k: str((root / v["blend"]).resolve()) for k, v in idx["models"].items() if (root / v["blend"]).exists()}
    sky = None
    if spec.site and spec.site.sky and spec.site.sky.hdri in idx.get("hdris", {}):
        e = idx["hdris"][spec.site.sky.hdri]
        if (root / e["hdr"]).exists():
            sky = {"asset": spec.site.sky.hdri, "hdr": str((root / e["hdr"]).resolve()), "web": str((root / e["web"]).resolve()), "sun": e.get("sun")}
    ground = None
    if spec.site and spec.site.terrain.source == "usgs" and idx.get("site"):
        g = idx["site"]
        folder = (root.parent / g["dir"]).resolve()
        if (folder / "site.json").exists():
            ground = {**json.loads((folder / "site.json").read_text(encoding="utf-8")), "dir": str(folder)}
    return {"root": str(root.resolve()), "materials": mats, "models": models, "sky": sky, "ground": ground, "license": "CC0 (polyhaven.com); the river rock and the Big Sur natives are made here"}
