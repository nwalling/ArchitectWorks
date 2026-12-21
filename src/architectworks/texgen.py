"""Texture sets made here rather than downloaded, for surfaces no photo
library has: written in the same shape as a Poly Haven set (colour, OpenGL
normal, roughness, AO/roughness/metal, height), so everything downstream
treats them alike.

``big_sur_river_rock``: a wall of rounded river cobbles set in mortar, the
way the Big Sur River leaves them. The river drains the Santa Lucia Range,
so its stones are mostly granite and granodiorite (pale grey, peppered with
dark mica), with banded grey gneiss and schist, white marble and quartzite,
some buff sandstone and greywacke, and the odd rust-stained one. Each tile
repeats without a seam.

``big_sur_living_roof``: a green roof at the end of a coast summer: mats of
Pacific stonecrop (blue-grey and wine-red rosettes, a few green), moss gone
gold where the sun dries it and staying green in the shade, and here and
there the pumice-and-grit growing medium showing through.

``hex_tile_charcoal``: a floor of hexagonal clay tiles about 8" across the
flats, charcoal with a little brown in it, each fired a shade differently
and worn to a soft sheen, in a paler sanded grout.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

VERSION = 2

# (weight, sRGB base colour, speckle: dark grains, light grains, banding)
BIG_SUR_RIVER_ROCK = [
    (0.32, (0.68, 0.67, 0.64), 0.10, 0.16, 0.0),  # granite / granodiorite
    (0.18, (0.58, 0.56, 0.53), 0.07, 0.10, 0.0),  # warm grey granite
    (0.14, (0.68, 0.62, 0.52), 0.03, 0.05, 0.0),  # buff sandstone
    (0.10, (0.80, 0.78, 0.73), 0.01, 0.03, 0.0),  # marble, quartzite
    (0.13, (0.42, 0.42, 0.41), 0.04, 0.07, 0.45),  # gneiss, schist
    (0.08, (0.52, 0.52, 0.48), 0.03, 0.05, 0.0),  # greywacke
    (0.05, (0.58, 0.50, 0.41), 0.02, 0.04, 0.0),  # rust-stained
]
MORTAR = (0.69, 0.66, 0.60)


def noise(shape: tuple[int, int], scale_px: float, rng) -> np.ndarray:
    """Tileable smooth noise (white noise low-passed in frequency space),
    zero mean, unit standard deviation."""
    h, w = shape
    f = np.fft.rfft2(rng.standard_normal(shape))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    f *= np.exp(-((fx**2 + fy**2) * (math.pi * scale_px) ** 2) / 2)
    n = np.fft.irfft2(f, s=shape)
    return (n - n.mean()) / (n.std() + 1e-12)


def blur(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian blur that wraps round the tile's edges."""
    h, w = a.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (math.pi * sigma_px) ** 2 * (fx**2 + fy**2)), s=a.shape)


def _ellipse(px: int, cx: float, cy: float, a: float, b: float, th: float, grow: float = 0.0, wobble=None):
    """Rows, columns (wrapped) and normalised radius of the pixels near an
    ellipse centred at (cx, cy) in pixels."""
    R = int(math.ceil(a + grow)) + 2
    ys = np.arange(int(cy) - R, int(cy) + R + 1)
    xs = np.arange(int(cx) - R, int(cx) + R + 1)
    dy, dx = np.meshgrid(ys - cy, xs - cx, indexing="ij")
    c, s = math.cos(th), math.sin(th)
    u, v = dx * c + dy * s, -dx * s + dy * c
    rho = np.sqrt((u / (a + grow)) ** 2 + (v / (b + grow)) ** 2)
    if wobble is not None:  # a river stone is only roughly an ellipse
        phi = np.arctan2(v / b, u / a)
        rho = rho * (1.0 + sum(w * np.cos(k * phi + ph) for k, w, ph in wobble))
    return ys % px, xs % px, rho


def river_rock(px: int = 2048, tile_m: float = 1.6, seed: int = 11) -> dict[str, np.ndarray]:
    """The maps of one tile, ``px`` square, ``tile_m`` wide: 'diff' (sRGB),
    'nor' (OpenGL), 'rough', 'arm' (AO, roughness, metal), 'disp' (height,
    0 at the deepest joint to 1 at the proudest stone), all floats 0..1.
    'relief_m' is the height range in metres."""
    rng = np.random.default_rng(seed)
    m = tile_m / px
    joint = 0.012 / m  # mortar between neighbours, at the least
    # pack the stones, biggest first, into a coarse grid of who is where,
    # then let each grow into the room round it, as a mason picks a stone
    # to fit the gap
    q = 4
    g = px // q
    owner = np.full((g, g), -1, np.int32)
    stones: list[list] = []

    def fits(i, cx, cy, a, b, th, wob) -> bool:
        ys, xs, rho = _ellipse(g, cx / q, cy / q, a / q + joint / q, b / q + joint / q, th, 0.0, wob)
        sub = owner[np.ix_(ys, xs)]
        return not ((rho <= 1.0) & (sub >= 0) & (sub != i)).any()

    def claim(i, cx, cy, a, b, th, wob) -> None:
        owner[owner == i] = -1
        ys, xs, rho = _ellipse(g, cx / q, cy / q, a / q + joint / (2 * q), b / q + joint / (2 * q), th, 0.0, wob)
        sub = owner[np.ix_(ys, xs)]
        sub[(rho <= 1.0) & (sub < 0)] = i
        owner[np.ix_(ys, xs)] = sub

    for a_m in np.linspace(0.14, 0.03, 23):
        for _ in range(int(320 * (0.14 / a_m))):
            a = a_m * rng.uniform(0.85, 1.15) / m
            b = a / rng.uniform(1.05, 1.7)
            th = rng.normal(0.0, 0.35)  # long sides lie roughly level, as laid
            wob = [(k, rng.uniform(0.0, {2: 0.07, 3: 0.04, 5: 0.015}[k]), rng.uniform(0, 2 * math.pi)) for k in (2, 3, 5)]
            cx, cy = rng.uniform(0, px), rng.uniform(0, px)
            if fits(len(stones), cx, cy, a, b, th, wob):
                stones.append([cx, cy, a, b, th, wob])
                claim(len(stones) - 1, cx, cy, a, b, th, wob)
    for _ in range(3):
        for i, st in enumerate(stones):
            cx, cy, a, b, th, wob = st
            for k in (1.12, 1.05):
                if fits(i, cx, cy, a * k, b * k, th, wob):
                    st[2], st[3] = a * k, b * k
                    claim(i, *st)
                    break
    weights = np.array([p[0] for p in BIG_SUR_RIVER_ROCK])
    kinds = rng.choice(len(BIG_SUR_RIVER_ROCK), len(stones), p=weights / weights.sum())

    # every pixel belongs to the stone it is nearest, measured in that
    # stone's own shape (so a big stone claims more); the joints run along
    # the borders, and an opening rounds each stone's corners off
    import cv2

    best = np.full((px, px), np.inf)
    ident = np.full((px, px), -1, np.int32)
    for i, (cx, cy, a, b, th, wob) in enumerate(stones):
        ys, xs, rho = _ellipse(px, cx, cy, a * 2.2, b * 2.2, th, 0.0, wob)
        rho = rho * 2.2
        sub_b, sub_i = best[np.ix_(ys, xs)], ident[np.ix_(ys, xs)]
        take = rho < sub_b
        sub_b[take], sub_i[take] = rho[take], i
        best[np.ix_(ys, xs)], ident[np.ix_(ys, xs)] = sub_b, sub_i
    P = int(0.12 / m)
    lab = np.pad(ident, P, mode="wrap")
    edge = np.zeros(lab.shape, bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        edge |= lab != np.roll(np.roll(lab, dy, 0), dx, 1)
    edge |= lab < 0
    dist = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    half = (joint / 2) * (1.0 + 0.15 * np.pad(noise((px, px), 60.0, rng), P, mode="wrap"))
    mask = (dist > half).astype(np.uint8)
    r_open = max(1, int(0.045 / m))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, disk)
    inner = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[P:-P, P:-P] * m  # metres in from the joint
    ident = np.where(mask[P:-P, P:-P] > 0, ident, -1)
    # a cobble's face: rounded shoulders over the first few centimetres, then
    # nearly flat; bigger stones stand prouder of the mortar
    size = np.array([min(s_[2], s_[3]) for s_ in stones]) * m
    proud = np.minimum(0.04, 0.3 * size)[np.clip(ident, 0, None)]
    shoulder = np.maximum(0.03, 0.7 * size)[np.clip(ident, 0, None)]
    t = np.clip(inner / shoulder, 0, 1)
    height = blur(np.where(ident >= 0, proud * np.sqrt(1 - (1 - t) ** 2), 0.0) / m, 0.0015 / m)
    stone = ident >= 0
    # mortar: struck back from the faces, with a fillet against each stone and sand in it
    mortar = blur(height, 0.012 / m) * 0.45 + noise((px, px), 1.5, rng) * 0.0008 / m
    height = np.where(stone, np.maximum(height, mortar), mortar)
    lo, hi = float(height.min()), float(height.max())
    disp = (height - lo) / (hi - lo)

    # colour
    base = np.array([BIG_SUR_RIVER_ROCK[k][1] for k in kinds])
    base = base * rng.uniform(0.88, 1.1, (len(stones), 1)) + rng.normal(0, 0.006, (len(stones), 3))
    col = np.empty((px, px, 3))
    col[:] = MORTAR
    col *= (1.0 + 0.06 * noise((px, px), 3.0, rng) + 0.05 * noise((px, px), 60.0, rng))[..., None]
    idx = np.clip(ident, 0, None)
    stone_rgb = base[idx]
    fine = noise((px, px), 0.8, rng)
    fine2 = noise((px, px), 1.2, rng)
    dark = np.array([BIG_SUR_RIVER_ROCK[k][2] for k in kinds])[idx]
    light = np.array([BIG_SUR_RIVER_ROCK[k][3] for k in kinds])[idx]
    band = np.array([BIG_SUR_RIVER_ROCK[k][4] for k in kinds])[idx]
    # granite's grains: dark mica and white feldspar, a millimetre or two across
    stone_rgb = np.where((fine > _quantile_z(1 - dark))[..., None], stone_rgb * 0.35, stone_rgb)
    stone_rgb = np.where((fine2 > _quantile_z(1 - light))[..., None], stone_rgb * 0.55 + 0.42, stone_rgb)
    # gneiss: light and dark bands across the stone
    th_s = np.array([s[4] for s in stones])[idx] + 0.9
    yy, xx = np.mgrid[0:px, 0:px]
    bands = np.sin((xx * np.cos(th_s) + yy * np.sin(th_s)) * m * 2 * math.pi / 0.012 + 3 * noise((px, px), 25, rng))
    stone_rgb *= (1.0 + 0.16 * band * bands)[..., None]
    # weathering: a broad mottle, and a little darker toward the shoulders
    stone_rgb *= (1.0 + 0.035 * noise((px, px), 40.0, rng))[..., None]
    col = np.where(stone[..., None], stone_rgb, col)
    ao = np.clip(1.0 - 3.2 * np.clip(blur(height, 0.02 / m) - height, 0, None) / (hi - lo), 0.25, 1.0)
    col = np.clip(col * (0.78 + 0.22 * ao)[..., None], 0, 1)

    rough = np.where(stone, 0.62 + 0.06 * fine, 0.93)
    rough = np.clip(rough, 0, 1)
    # normal from the height, in metres per metre, wrapped
    dhx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2.0
    dhy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / 2.0
    n = np.stack([-dhx, dhy, np.ones_like(height)], -1)  # OpenGL: image rows run down, v runs up
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    arm = np.stack([ao, rough, np.zeros_like(rough)], -1)
    return {"diff": col, "nor": n * 0.5 + 0.5, "rough": rough, "arm": arm, "disp": disp, "relief_m": (hi - lo) * m, "stones": len(stones)}


def _quantile_z(p):
    """The value a unit normal exceeds with probability 1 - p (approximate
    inverse CDF), elementwise."""
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    t = np.sqrt(-2 * np.log(np.where(p < 0.5, p, 1 - p)))
    z = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t**3)
    return np.where(p < 0.5, -z, z)


# (name, sRGB, roughness, weight bias): what covers a green roof in late summer
LIVING_ROOF = [
    ("moss_green", (0.19, 0.24, 0.10), 0.96, 0.0),
    ("moss_gold", (0.40, 0.36, 0.18), 0.95, 0.1),
    ("sedum_blue", (0.38, 0.44, 0.38), 0.55, 0.45),
    ("sedum_red", (0.38, 0.21, 0.17), 0.55, 0.25),
    ("sedum_green", (0.30, 0.38, 0.15), 0.55, 0.35),
    ("medium", (0.47, 0.43, 0.38), 0.90, -0.7),
]
SEDUM = {"sedum_blue", "sedum_red", "sedum_green"}


def living_roof(px: int = 2048, tile_m: float = 1.2, seed: int = 23) -> dict[str, np.ndarray]:
    """The maps of one tile of green roof, as ``river_rock``'s. Patches of
    moss and stonecrop a hand or two across; the stonecrop drawn as
    rosettes of fleshy leaves, a few millimetres to a centimetre and a half
    across, crowded together and paler at the waxy tips."""
    rng = np.random.default_rng(seed)
    m = tile_m / px
    names = [c[0] for c in LIVING_ROOF]
    # patches: each cover's own smooth field, the strongest wins, blended a little at the seams
    fields = np.stack([noise((px, px), 0.09 / m, rng) + 0.35 * noise((px, px), 0.02 / m, rng) + c[3] for c in LIVING_ROOF])
    label = np.argmax(fields, 0)
    soft = np.exp((fields - fields.max(0, keepdims=True)) * 3.0)
    soft /= soft.sum(0, keepdims=True)
    base = np.array([c[1] for c in LIVING_ROOF])
    col = np.einsum("khw,kc->hwc", soft, base)
    rough = np.einsum("khw,k->hw", soft, np.array([c[2] for c in LIVING_ROOF]))
    is_moss = np.isin(label, [names.index("moss_green"), names.index("moss_gold")])
    is_medium = label == names.index("medium")

    # moss: a fine fuzz, a little proud of the medium
    fuzz = noise((px, px), 1.2, rng)
    tuft = noise((px, px), 5.0, rng)
    height = np.where(is_moss, 0.006 + 0.0025 * tuft + 0.001 * fuzz, 0.0)
    col *= (1.0 + np.where(is_moss, 0.10 * fuzz + 0.08 * tuft, 0.0))[..., None]
    # the medium: grit and pumice, pale and rusty
    grit = noise((px, px), 1.5, rng)
    col = np.where((is_medium & (grit > 1.1))[..., None], col * 0.55 + np.array([0.36, 0.33, 0.29]), col)
    height = np.where(is_medium, 0.001 * np.clip(grit, 0, None), height)

    # stonecrop: rosettes, laid until the mat closes, each coloured by its patch
    rosette_h = np.zeros((px, px))
    rosette_c = np.zeros((px, px, 3))
    rosette_w = np.zeros((px, px))
    tips = {"sedum_blue": (0.60, 0.63, 0.57), "sedum_red": (0.56, 0.31, 0.24), "sedum_green": (0.50, 0.56, 0.28)}
    sedum_ids = [names.index(n) for n in SEDUM]
    want = int(1.5 * px * px / ((0.0045 / m) ** 2 * math.pi))
    tries = 0
    laid = 0
    while laid < want and tries < want * 4:
        tries += 1
        cx, cy = rng.uniform(0, px, 2)
        k = int(label[int(cy) % px, int(cx) % px])
        if k not in sedum_ids:
            continue
        r = rng.uniform(0.0025, 0.0065) / m
        ys, xs, rho = _ellipse(px, cx, cy, r, r * rng.uniform(0.85, 1.0), rng.uniform(0, math.pi))
        dy, dx = np.meshgrid(ys - cy, xs - cx, indexing="ij")
        phi = np.arctan2(dy, dx) + rng.uniform(0, 2 * math.pi)
        leaves = rng.integers(8, 14)
        petal = 0.5 + 0.5 * np.cos(leaves * phi + 2.5 * rho)  # leaves spiral a little
        inside = rho < 1.0
        h = np.where(inside, (0.004 + 0.006 * r * m / 0.0065) * np.sqrt(np.clip(1 - rho**2, 0, 1)) * (0.75 + 0.25 * petal), 0.0)
        sub_h = rosette_h[np.ix_(ys, xs)]
        top = h > sub_h
        if not top.any():
            continue
        name = LIVING_ROOF[k][0]
        # each rosette its own shade, and the patch's neighbours bleed in at the seams
        body = np.einsum("k,kc->c", soft[:, int(cy) % px, int(cx) % px], base) * rng.uniform(0.85, 1.12)
        tip = np.array(tips[name]) * rng.uniform(0.9, 1.05)
        t = np.clip(rho * (0.6 + 0.4 * petal), 0, 1)[..., None] ** 2
        c = body * (1 - t) + tip * t
        c *= (0.84 + 0.16 * petal)[..., None]  # shade between the leaves
        rosette_h[np.ix_(ys, xs)] = np.where(top, h, sub_h)
        sub_c = rosette_c[np.ix_(ys, xs)]
        rosette_c[np.ix_(ys, xs)] = np.where(top[..., None], c, sub_c)
        rosette_w[np.ix_(ys, xs)] = np.maximum(rosette_w[np.ix_(ys, xs)], inside.astype(float))
        laid += 1
    on = rosette_w > 0
    col = np.where(on[..., None], rosette_c, col * np.where(np.isin(label, sedum_ids), 0.6, 1.0)[..., None])  # gaps in a mat are dark
    height = np.where(on, np.maximum(height, rosette_h + 0.002), height)
    rough = np.where(on, 0.5 + 0.1 * fuzz, rough)

    height = blur(height, 0.0006 / m)
    lo, hi = float(height.min()), float(height.max())
    disp = (height - lo) / (hi - lo)
    ao = np.clip(1.0 - 2.5 * np.clip(blur(height, 0.01 / m) - height, 0, None) / (hi - lo), 0.3, 1.0)
    col = np.clip(col * (0.7 + 0.3 * ao)[..., None], 0, 1)
    rough = np.clip(rough, 0, 1)
    hm = height / m  # metres per pixel -> slope
    dhx = (np.roll(hm, -1, 1) - np.roll(hm, 1, 1)) / 2.0
    dhy = (np.roll(hm, -1, 0) - np.roll(hm, 1, 0)) / 2.0
    n = np.stack([-dhx, dhy, np.ones_like(hm)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    arm = np.stack([ao, rough, np.zeros_like(rough)], -1)
    return {"diff": col, "nor": n * 0.5 + 0.5, "rough": rough, "arm": arm, "disp": disp, "relief_m": hi - lo, "rosettes": laid}


HEX_COLUMNS, HEX_ROWS = 7, 8  # tiles across one repeat, and rows up it: regular to within 1 %


def hex_tile(px: int = 2048, tile_m: float = 1.42, seed: int = 31) -> dict[str, np.ndarray]:
    """Hexagonal floor tiles, points up, with grouted joints."""
    rng = np.random.default_rng(seed)
    m = tile_m / px
    w = tile_m / HEX_COLUMNS  # across the flats
    row = tile_m / HEX_ROWS
    y, x = np.meshgrid((np.arange(px) + 0.5) * m, (np.arange(px) + 0.5) * m, indexing="ij")
    # the nearest two tile centres: how far to the joint between them
    best, second = np.full((px, px), np.inf), np.full((px, px), np.inf)
    gap2 = np.zeros((px, px))
    label = np.zeros((px, px), int)
    cxs, cys = np.zeros((px, px)), np.zeros((px, px))
    sx, sy = np.zeros((px, px)), np.zeros((px, px))
    for r in range(-1, HEX_ROWS + 1):
        for c in range(-1, HEX_COLUMNS + 1):
            cx, cy = (c + 0.5 + 0.5 * (r % 2)) * w, (r + 0.5) * row
            d = np.hypot(x - cx, y - cy)
            closer = d < best
            sx, sy = np.where(closer, cxs, np.where(d < second, cx, sx)), np.where(closer, cys, np.where(d < second, cy, sy))
            second = np.where(closer, best, np.minimum(second, d))
            best = np.where(closer, d, best)
            label = np.where(closer, (r % HEX_ROWS) * HEX_COLUMNS + c % HEX_COLUMNS, label)
            cxs, cys = np.where(closer, cx, cxs), np.where(closer, cy, cys)
    apart = np.maximum(np.hypot(sx - cxs, sy - cys), 1e-9)
    gap2 = (second**2 - best**2) / (2 * apart)  # distance to the line midway between the two
    n = HEX_COLUMNS * HEX_ROWS
    shade = rng.normal(1.0, 0.10, n).clip(0.78, 1.25)
    warm = rng.normal(0.0, 0.5, n).clip(-1, 1)
    tilt = rng.normal(0.0, 0.0011, (n, 2))  # no tile lies dead level
    base = np.array([0.205, 0.190, 0.178])
    brown = np.array([0.030, 0.008, -0.010])
    cloud = noise((px, px), 0.05 / m, rng)
    grain = noise((px, px), 0.003 / m, rng)
    col = (base + warm[label][..., None] * brown) * (shade[label] * (1.0 + 0.10 * cloud + 0.035 * grain))[..., None]
    joint = 0.0028  # half the joint
    edge = np.clip((gap2 - joint) / 0.0025, 0, 1)  # 0 in the grout, 1 on the tile
    lip = np.sin(edge * math.pi / 2)
    sand = noise((px, px), 0.0012 / m, rng)
    grout = np.array([0.47, 0.44, 0.40]) * (1.0 + 0.10 * sand + 0.08 * cloud)[..., None]
    on = np.clip((gap2 - joint) / 0.0009 + 0.5, 0, 1)[..., None]
    col = grout * (1 - on) + col * on
    # worn edges take the light
    rim = np.exp(-(((gap2 - joint - 0.0018) / 0.0013) ** 2))[..., None]
    col = col * (1 + 0.16 * rim)
    height = 0.0022 * lip + 0.0002 * cloud + 0.00006 * grain
    height = height + (tilt[label, 0] * (x - cxs) + tilt[label, 1] * (y - cys)) * edge
    rough = np.where(on[..., 0] > 0.5, 0.40 + 0.07 * cloud + 0.03 * grain, 0.92)
    lo, hi = float(height.min()), float(height.max())
    ao = np.where(edge < 1, 0.72 + 0.28 * edge, 1.0)
    hm = height / m
    dhx = (np.roll(hm, -1, 1) - np.roll(hm, 1, 1)) / 2.0
    dhy = (np.roll(hm, -1, 0) - np.roll(hm, 1, 0)) / 2.0
    nor = np.stack([-dhx, dhy, np.ones_like(hm)], -1)
    nor /= np.linalg.norm(nor, axis=-1, keepdims=True)
    rough = np.clip(rough, 0, 1)
    return {"diff": np.clip(col, 0, 1), "nor": nor * 0.5 + 0.5, "rough": rough, "arm": np.stack([ao, rough, np.zeros_like(rough)], -1), "disp": (height - lo) / (hi - lo), "relief_m": hi - lo}


GENERATED = {
    "hex_tile_charcoal": {"make": hex_tile, "tile_m": 1.42, "version": 1, "note": "charcoal hexagonal clay tiles in pale grout"},
    "big_sur_river_rock": {"make": river_rock, "tile_m": 1.6, "note": "rounded Big Sur River cobbles in mortar"},
    "big_sur_living_roof": {"make": living_roof, "tile_m": 1.2, "version": 1, "note": "stonecrop and moss on a green roof, late summer"},
}


def write(asset: str, root: Path, resolution: str = "2k", log=print) -> dict:
    """Make the set if it is missing or out of date; return its index entry
    (paths relative to ``root``), like a downloaded set's."""
    import json

    import cv2

    g = GENERATED[asset]
    px = {"1k": 1024, "2k": 2048, "4k": 4096}[resolution]
    d = root / "textures" / asset
    stamp = {"version": g.get("version", VERSION), "px": px, "tile_m": g["tile_m"]}
    files = {k: d / f"{asset}_{k}_{resolution}.{'png' if k in ('nor', 'disp') else 'jpg'}" for k in ("diff", "nor", "rough", "arm", "disp")}
    stamp_path = d / "made.json"
    if not (stamp_path.exists() and json.loads(stamp_path.read_text()) == stamp and all(f.exists() for f in files.values())):
        log(f"  texture {asset} ({resolution}, made here: {g['note']})")
        maps = g["make"](px=px, tile_m=g["tile_m"])
        d.mkdir(parents=True, exist_ok=True)
        for k, f in files.items():
            a = maps[k]
            if a.ndim == 3:
                a = a[..., ::-1]  # OpenCV writes BGR
            if k in ("nor", "disp"):
                cv2.imwrite(str(f), np.round(np.clip(a, 0, 1) * 65535).astype(np.uint16))
            else:
                cv2.imwrite(str(f), np.round(np.clip(a, 0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        stamp_path.write_text(json.dumps(stamp) + "\n")
    tile_mm = round(g["tile_m"] * 1000)
    return {"dimensions_mm": [tile_mm, tile_mm], "resolution": resolution, "generated": True, "maps": {k: str(f.relative_to(root)) for k, f in files.items()}}
