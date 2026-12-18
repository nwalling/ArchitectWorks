"""The real ground round a site: USGS 3DEP elevation and NAIP aerial
photographs (both public domain), fetched once and read in plan
coordinates.

The house's own plan is laid on the map with its centre at the site's
latitude and longitude and its true north where the drawings put it. Every
raster is fetched in plain latitude and longitude over a square a given
number of metres across, so that over a few kilometres a degree can be taken
as a fixed number of metres (the error over 6 km is a few centimetres).

What comes out, per layer, is an image in plan coordinates: heights for the
terrain, colour for the ground, and a land-cover map (water, bare, grass,
scrub, canopy) that says where to plant what.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "ArchitectWorks-asset-fetch/0.1"
ELEVATION = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
IMAGERY = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage"

# name: (service, half-width as a multiple of the detailed extent, metres a pixel, kind)
LAYERS = {
    "dem_near": (ELEVATION, 1.0, 1.0, "dem"),
    "dem_far": (ELEVATION, 10.0, 15.0, "dem"),
    "photo_near": (IMAGERY, 1.0, 0.5, "NaturalColor"),
    "photo_far": (IMAGERY, 10.0, 6.0, "NaturalColor"),
    "infrared_near": (IMAGERY, 1.0, 1.0, "FalseColorComposite"),
}
COVER = ["water", "bare", "grass", "scrub", "canopy"]
NODATA_BELOW = -100.0  # metres; lower is "no data" (open sea, for 3DEP)


def _smoothstep(a, b, x):
    _, np = _cv()
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def metres_per_degree(lat: float) -> tuple[float, float]:
    """(along a meridian, along a parallel) at ``lat`` (WGS 84)."""
    p = math.radians(lat)
    m_lat = 111132.92 - 559.82 * math.cos(2 * p) + 1.175 * math.cos(4 * p)
    m_lon = 111412.84 * math.cos(p) - 93.5 * math.cos(3 * p)
    return m_lat, m_lon


def _cv():
    import cv2
    import numpy as np

    return cv2, np


def _get(url: str, params: dict) -> bytes:
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def fetch_layer(name: str, lat: float, lon: float, extent_m: float, dest: Path, log=print) -> dict:
    service, k, px_m, kind = LAYERS[name]
    half = extent_m * k
    m_lat, m_lon = metres_per_degree(lat)
    dlat, dlon = half / m_lat, half / m_lon
    n = int(round(2 * half / px_m))
    params = {
        "bbox": f"{lon - dlon:.7f},{lat - dlat:.7f},{lon + dlon:.7f},{lat + dlat:.7f}",
        "bboxSR": 4326,
        "imageSR": 4326,
        "size": f"{n},{n}",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "json",
    }
    if kind == "dem":
        # an explicit no-data value: without one, tiles with no data at all
        # (open sea) are left out of the file, which some readers reject
        params.update(format="tiff", pixelType="F32", noData=-9999, noDataInterpretation="esriNoDataMatchAny")
        ext = "tif"
    else:
        params.update(format="png", renderingRule=json.dumps({"rasterFunction": kind}))
        ext = "png"
    info = json.loads(_get(service, params))
    if "href" not in info:
        raise RuntimeError(f"{name}: {info}")
    data = _get(info["href"], {})
    path = dest / f"{name}.{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    e = info["extent"]
    log(f"  site {name}: {info['width']}x{info['height']} px, {len(data) / 1e6:.1f} MB")
    return {"file": path.name, "extent": [e["xmin"], e["ymin"], e["xmax"], e["ymax"]], "size": [info["width"], info["height"]], "kind": kind}


def fetch(lat: float, lon: float, extent_m: float, root: Path, log=print) -> dict[str, Any]:
    """Every layer round (lat, lon), into ``root``/site/<lat>_<lon>/;
    skipped when already there for the same extent. Returns the layers'
    index, with ``dir`` relative to ``root``."""
    dest = root / "site" / f"{lat:.5f}_{lon:.5f}"
    meta_path = dest / "site.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("extent_m") == extent_m and all((dest / v["file"]).exists() for v in meta["layers"].values()):
            return {**meta, "dir": str(dest.relative_to(root))}
    meta = {
        "source": "USGS 3DEP elevation and NAIP/HRO aerial imagery (The National Map), public domain",
        "lat": lat,
        "lon": lon,
        "extent_m": extent_m,
        "layers": {name: fetch_layer(name, lat, lon, extent_m, dest, log) for name in LAYERS},
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    return {**meta, "dir": str(dest.relative_to(root))}


# ---- reading in plan coordinates -----------------------------------------------------


class Ground:
    """The fetched layers, read at plan points. ``anchor`` is the plan point
    (metres) that stands at the site's latitude and longitude, and
    ``true_north_deg`` the plan direction of north, counter-clockwise from
    plan +X."""

    def __init__(self, meta: dict, folder: str | Path, anchor: tuple[float, float], true_north_deg: float):
        cv2, np = _cv()
        self.meta, self.dir = meta, Path(folder)
        self.lat, self.lon = meta["lat"], meta["lon"]
        self.m_lat, self.m_lon = metres_per_degree(self.lat)
        self.ax, self.ay = anchor
        t = math.radians(true_north_deg)
        self.n = (math.cos(t), math.sin(t))
        self.e = (math.cos(t - math.pi / 2), math.sin(t - math.pi / 2))
        self._img: dict[str, Any] = {}
        self.clearing: tuple | None = None
        self.mown: tuple | None = None
        self.bare: Any = None
        self.beds: tuple | None = None

    # plan (X, Y) <-> map
    def to_pixel(self, name: str, X, Y):
        """Fractional (column, row) of plan points in layer ``name``."""
        _, np = _cv()
        L = self.meta["layers"][name]
        x0, y0, x1, y1 = L["extent"]
        w, h = L["size"]
        dx, dy = np.asarray(X, float) - self.ax, np.asarray(Y, float) - self.ay
        east = dx * self.e[0] + dy * self.e[1]
        north = dx * self.n[0] + dy * self.n[1]
        lon = self.lon + east / self.m_lon
        lat = self.lat + north / self.m_lat
        return (lon - x0) / (x1 - x0) * w - 0.5, (y1 - lat) / (y1 - y0) * h - 0.5

    def image(self, name: str):
        cv2, np = _cv()
        if name not in self._img:
            L = self.meta["layers"][name]
            img = cv2.imread(str(self.dir / L["file"]), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(self.dir / L["file"])
            if L["kind"] == "dem":
                img = img.astype(np.float32)
                img[~np.isfinite(img) | (img < NODATA_BELOW)] = np.nan
            else:
                img = img[..., 2::-1].astype(np.float32) / 255.0  # RGB, 0-1
            self._img[name] = img
        return self._img[name]

    def sample(self, name: str, X, Y):
        """Bilinear values at plan points (NaN outside the layer); the
        photographs with the clearing (clear_round) applied."""
        _, np = _cv()
        out = self._sample(name, X, Y)
        if self.clearing is None or self.meta["layers"][name]["kind"] == "dem":
            return out
        dist, r0, r1, (ox, oy) = self.clearing
        X, Y = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float))
        w = 1.0 - _smoothstep(r0, r1, dist(X, Y))
        if not np.any(w > 0):
            return out
        sel = w > 0
        moved = self._sample(name, X[sel] + ox, Y[sel] + oy)
        ws = w[sel].reshape((-1,) + (1,) * (out.ndim - X.ndim))
        out[sel] = out[sel] * (1.0 - ws) + moved * ws
        return out

    def clear_round(self, dist, r0: float, r1: float, offset: tuple[float, float]) -> None:
        """Within ``r0`` of the building (``dist(X, Y)``: plan distance from
        its outline), the photographs show the site ``offset`` away instead,
        easing back to what is really there by ``r1``. A map pin often lands
        where a house, a pool and a drive already are; the new house replaces
        them, and what grows round it is borrowed from next door."""
        self.clearing = (dist, r0, r1, tuple(offset))

    def mow(self, dist, r: float) -> None:
        """Within about ``r`` of the building (``dist`` as for clear_round),
        the ground is grass whatever grew there: the defensible space a fire
        marshal asks for round a house in the hills, kept mown."""
        self.mown = (dist, r)

    def lay_bare(self, dist) -> None:
        """Bare earth inside an outline (``dist``: signed distance from it,
        negative inside), whatever the photographs show: a graded pad or
        yard. The edge wanders a metre or two (bare_inside)."""
        self.bare = dist

    def bare_inside(self, X, Y):
        """Plan points on the bare ground of lay_bare."""
        _, np = _cv()
        if self.bare is None:
            return np.zeros(np.shape(X), bool)
        return self.bare(X, Y) + ragged(X, Y, 1.5) < 0

    BEDS_INSET = 0.8  # m the beds keep inside the bare pad's edge
    BEDS_SOFT = 0.12  # m over which a bed's gravel gives way to the ground round it

    def lay_beds(self, dist, out: float) -> None:
        """Gravel garden beds out to about ``out`` from the building
        (``dist`` as for clear_round), their edge wandering a metre or
        two, and on a bare pad (lay_bare) kept a little inside it."""
        self.beds = (dist, out)

    def beds_cover(self, X, Y):
        """How much of the ground at plan points is bed gravel: 1 in a bed, 0
        outside, easing over BEDS_SOFT at the edge."""
        _, np = _cv()
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        if self.beds is None:
            return np.zeros(np.shape(X), np.float32)
        dist, out = self.beds
        # a wobble of its own, so the beds' edge does not run parallel to the pad's
        s = out - (dist(X, Y) + ragged(X + 41.0, Y - 17.0, 1.5))
        if self.bare is not None:
            s = np.minimum(s, -(self.bare(X, Y) + ragged(X, Y, 1.5)) - self.BEDS_INSET)
        return np.clip(0.5 + s / self.BEDS_SOFT, 0.0, 1.0).astype(np.float32)

    def in_beds(self, X, Y):
        """Plan points in the beds."""
        return self.beds_cover(X, Y) >= 0.5

    def classes(self, X, Y, rgb=None, ir=None, z=None):
        """Land cover at plan points (an index into COVER), mown and bare
        ground and the gravel beds included."""
        _, np = _cv()
        rgb = self.sample("photo_near", X, Y) if rgb is None else rgb
        ir = self.sample("infrared_near", X, Y) if ir is None else ir
        z = self.elevation(X, Y) if z is None else z
        c = classify(ir, rgb, z)
        if self.mown is not None:
            dist, r = self.mown
            c[(dist(X, Y) + ragged(X, Y) < r) & (c != COVER.index("water"))] = COVER.index("grass")
        if self.bare is not None:
            c[self.bare_inside(X, Y) & (c != COVER.index("water"))] = COVER.index("bare")
        if self.beds is not None:  # gravel: nothing wild grows in it
            c[self.in_beds(X, Y) & (c != COVER.index("water"))] = COVER.index("bare")
        return c

    def find_patch(self, dist, r1: float, box: tuple[float, float, float, float], reach: float, step: float = 8.0):
        """The offset (within ``reach``) of a patch of hillside to put round the
        building out to ``r1``: nothing bare to the near-infrared camera in it
        (buildings, roads, pools), no water, about as much tree canopy as round
        about, and, just outside it, ground that looks like the ground just
        outside the clearing does, place for place (blurred to about 10 m), so
        what is borrowed carries on from what is there. Returns the offset and
        its score (lower is better)."""
        _, np = _cv()
        x0, y0, x1, y1 = box
        XX, YY = np.meshgrid(np.arange(x0 - r1 - 30, x1 + r1 + 30, 3.0), np.arange(y0 - r1 - 30, y1 + r1 + 30, 3.0))
        d = dist(XX, YY)
        disk, ring = (d > -2.0) & (d < r1), (d >= r1) & (d < r1 + 30.0)
        X, Y, rx, ry = XX[disk], YY[disk], XX[ring], YY[ring]
        soft = self._blurred("photo_near", 10.0)
        here = self._sample_img(soft, "photo_near", rx, ry)
        trees = float(np.mean(classify(self._sample("infrared_near", rx, ry), self._sample("photo_near", rx, ry), self.elevation(rx, ry)) == COVER.index("canopy")))
        best, best_score = (0.0, 0.0), float("inf")
        for ox in np.arange(-reach, reach + 1e-6, step):
            for oy in np.arange(-reach, reach + 1e-6, step):
                if math.hypot(ox, oy) < r1:
                    continue
                there = self._sample_img(soft, "photo_near", rx + ox, ry + oy)
                if not np.all(np.isfinite(there)):
                    continue
                seam = float(np.mean(np.abs(there - here).sum(-1)))
                if seam * 6.0 >= best_score:
                    continue
                ir = self._sample("infrared_near", X + ox, Y + oy)
                rgb = self._sample("photo_near", X + ox, Y + oy)
                if not (np.all(np.isfinite(ir)) and np.all(np.isfinite(rgb))):
                    continue
                ndvi = (ir[:, 0] - ir[:, 1]) / np.maximum(ir[:, 0] + ir[:, 1], 1e-3)
                c = classify(ir, rgb, self.elevation(X + ox, Y + oy))
                score = seam * 6.0 + 15.0 * float(np.mean(ndvi < 0.08)) + 10.0 * float(np.mean(c == COVER.index("water"))) + 3.0 * abs(float(np.mean(c == COVER.index("canopy"))) - trees)
                if score < best_score:
                    best, best_score = (float(ox), float(oy)), score
        return best, best_score

    def _blurred(self, name: str, metres: float):
        """Layer ``name`` blurred by about ``metres`` (for comparing places)."""
        cv2, np = _cv()
        key = f"{name}@{metres}"
        if key not in self._img:
            L = self.meta["layers"][name]
            px = (L["extent"][2] - L["extent"][0]) * self.m_lon / L["size"][0]
            self._img[key] = cv2.GaussianBlur(self.image(name), (0, 0), metres / px / 2.0)
        return self._img[key]

    def _sample(self, name: str, X, Y):
        return self._sample_img(self.image(name), name, X, Y)

    def _sample_img(self, img, name: str, X, Y):
        cv2, np = _cv()
        X, Y = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float))
        c, r = self.to_pixel(name, X.ravel(), Y.ravel())
        # remap wants maps under 32767 a side: lay the points out in rows
        n, W = c.size, 4096
        pad = (-n) % W
        cm = np.pad(c.astype(np.float32), (0, pad)).reshape(-1, W)
        rm = np.pad(r.astype(np.float32), (0, pad)).reshape(-1, W)
        out = cv2.remap(img, cm, rm, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
        out = out.reshape((-1,) + img.shape[2:])[:n]
        return out.reshape(X.shape + img.shape[2:])

    def elevation(self, X, Y):
        """Metres above sea level: the 1 m survey, the 15 m one beyond it,
        and the sea (0) where neither has data."""
        _, np = _cv()
        near = self.sample("dem_near", X, Y)
        far = self.sample("dem_far", X, Y)
        z = np.where(np.isfinite(near), near, far)
        return np.where(np.isfinite(z), z, -2.0)

    def raster(self, name: str, box: tuple[float, float, float, float], px_m: float):
        """Layer ``name`` resampled onto a plan-aligned grid over ``box``
        (x0, y0, x1, y1), pixel centres px_m apart, first row at the top
        (largest Y), as an image file is stored."""
        return self.sample(name, *self.grid(box, px_m))

    def grid(self, box: tuple[float, float, float, float], px_m: float):
        """Plan points of a raster over ``box``, first row at the top."""
        _, np = _cv()
        x0, y0, x1, y1 = box
        nx, ny = int(round((x1 - x0) / px_m)), int(round((y1 - y0) / px_m))
        return np.meshgrid(x0 + (np.arange(nx) + 0.5) * px_m, y1 - (np.arange(ny) + 0.5) * px_m)

    def seasonal(self, box: tuple[float, float, float, float], px_m: float):
        """The near photograph over ``box``, regraded (season), and as taken."""
        XX, YY = self.grid(box, px_m)
        rgb, ir, z = self.sample("photo_near", XX, YY), self.sample("infrared_near", XX, YY), self.elevation(XX, YY)
        return season(rgb, ir, z, cover=self.classes(XX, YY, rgb, ir, z)), rgb

    def cover(self, X, Y):
        """Land cover at plan points, as an index into COVER."""
        return self.classes(X, Y)


def classify(ir, rgb, z):
    """COVER index from false colour (NIR, red, green), true colour and
    elevation. Vegetation by the normalised difference of near infrared and
    red; within it, the strongest (or darkest) is tree canopy and the rest
    scrub;
    without it, pale ground is bare (roads, rock, sand) and the rest is
    dry grass; at or below sea level, water."""
    _, np = _cv()
    nir, red = ir[..., 0], ir[..., 1]
    ndvi = (nir - red) / np.maximum(nir + red, 1e-3)
    luma = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    out = np.full(np.shape(z), COVER.index("grass"), np.int8)
    out[(ndvi < 0.05) & (luma > 0.5)] = COVER.index("bare")
    out[ndvi > 0.15] = COVER.index("scrub")
    out[(ndvi > 0.38) | ((ndvi > 0.28) & (luma < 0.28))] = COVER.index("canopy")
    out[~np.isfinite(ndvi)] = COVER.index("grass")
    out[np.asarray(z) < 1.0] = COVER.index("water")
    return out


# What each cover looks like on the ground in a Big Sur September (sRGB):
# annual grass gone to straw, grey-green coastal sage and coyote brush, the
# dark of oak, bay and redwood, and dusty tan roads. The photographs are
# flown in a greener month, through a camera with its own cast.
SEASON = {"grass": (0.64, 0.54, 0.35), "scrub": (0.42, 0.42, 0.30), "canopy": (0.22, 0.26, 0.15), "bare": (0.64, 0.57, 0.47)}


def ragged(X, Y, amp: float = 4.0):
    """A smooth, deterministic wobble of about +-``amp`` metres, to take the
    compass-drawn look off an edge."""
    _, np = _cv()
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    return amp * (0.6 * np.sin(0.23 * X + 1.3) * np.sin(0.19 * Y + 0.4) + 0.4 * np.sin(0.51 * X - 0.37 * Y + 2.1))


def season(rgb, ir, z, keep: float = 0.2, cover=None):
    """The aerial photograph regraded to the season: each pixel takes its
    cover's colour (SEASON, softened across cover edges) at the photograph's
    own light and dark relative to that cover, so roads, trails, shadows and
    the grain of the scrub stay where they are, with ``keep`` of the
    photograph's own colour left in. Water stays as photographed."""
    cv2, np = _cv()
    rgb = np.asarray(rgb, np.float32)
    c0 = classify(ir, rgb, z)  # what the photograph shows, for its light and dark
    c = c0 if cover is None else cover  # what is there now, for its colour
    lum = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    target = np.zeros(rgb.shape, np.float32)
    ref = np.full(lum.shape, float(np.nanmedian(lum)), np.float32)  # each cover's typical brightness
    for name, col in SEASON.items():
        target[c == COVER.index(name)] = col
        m = (c0 == COVER.index(name)) & np.isfinite(lum)
        if m.any():
            ref[m] = max(float(np.median(lum[m])), 1e-3)
    water = c == COVER.index("water")
    # soften the cover map (and its brightness references with it, so the
    # ratio does not jump where one cover gives way to the next)
    target, ref = cv2.GaussianBlur(target, (0, 0), 4.0), cv2.GaussianBlur(ref, (0, 0), 4.0)
    ratio = np.clip(np.nan_to_num(lum, nan=1.0) / ref, 0.45, 1.9)
    graded = target * ratio[..., None] ** 0.85
    out = (1.0 - keep) * graded + keep * rgb
    out[water] = rgb[water]
    out[~np.isfinite(rgb).all(-1)] = np.nan
    return np.clip(out, 0.0, 1.0)


def colour_fit(src, dst):
    """The 3x4 colour matrix taking ``src`` colours most nearly to ``dst``
    (least squares), for grading the far photograph as the near one was."""
    _, np = _cv()
    a = np.asarray(src, float).reshape(-1, 3)
    b = np.asarray(dst, float).reshape(-1, 3)
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    a, b = a[ok], b[ok]
    if len(a) > 200_000:
        pick = np.random.default_rng(0).choice(len(a), 200_000, replace=False)
        a, b = a[pick], b[pick]
    A = np.column_stack([a, np.ones(len(a))])
    M, *_ = np.linalg.lstsq(A, b, rcond=None)
    return M.T  # 3x4


def apply_colour(M, rgb):
    _, np = _cv()
    rgb = np.asarray(rgb, np.float32)
    return np.clip(rgb @ M[:, :3].T.astype(np.float32) + M[:, 3].astype(np.float32), 0.0, 1.0)


def write_texture(path: Path, rgb, quality: int = 90) -> None:
    cv2, np = _cv()
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.nan_to_num(np.asarray(rgb, np.float32), nan=0.0)
    alpha = np.isfinite(np.asarray(rgb, np.float32)).all(-1)
    out = np.dstack([np.clip(img[..., ::-1] * 255 + 0.5, 0, 255), alpha * 255]).astype(np.uint8)
    if path.suffix == ".png":
        cv2.imwrite(str(path), out)
    else:
        cv2.imwrite(str(path), out[..., :3], [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix == ".jpg" else [cv2.IMWRITE_WEBP_QUALITY, quality])
