"""Fitting the pieces to one another.

Each generator lays out its own element exactly, but where elements meet,
two pieces can end up filling the same space: a rafter running on into the
ring it bears on, a trellis slat through the cone above it, a glass pane
into the header over it. Here, as a carpenter scribes a board to the stone
it meets, one of the two is cut to fit round the other.

Which piece gives way follows the order of building: masonry first, then
the posts and the rings they carry, the roofs, the beams, the trim, and the
glass last. A piece is cut by the finished shapes of the pieces that rank
above it, so a space freed higher up is not cut twice.

Two pavilions' roofs, rafters, trim and trellises meet on the line midway
between their centres instead: each is trimmed back to that line where it
runs under or through the other's. Neighbouring cones of one pitch then
meet in a clean valley, and trellis slats butt end to end instead of
crossing.

Slivers a cut leaves behind, such as the stub of a rafter inside the ring's
opening or the tip of one standing proud of the roof deck, are dropped.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import manifold3d as mf
import numpy as np
from shapely.geometry import MultiPoint

from architectworks.geom import mesh as g
from architectworks.resolve.model import LOOSE, Model, Placement

MIN_OVERLAP_M3 = 2e-6  # 2 cm3: below this, pieces only touch
MIN_PIECE_M3 = 1e-7
KEEP_FRACTION = 0.25  # a new fragment this share of its part's largest piece is kept
KEEP_M3 = 0.004  # and so is any fragment at least this big
SLOTS = 16  # face ids carry the piece's index and the face's material slot
FOREIGN = (1 << 30) - 1  # faces of a cutter that is not a piece (the midway cuts)

# (kind, rank): a kind is a placement id less its element and trailing indices
RANKS: list[tuple[str, int]] = [
    (r"wall(\..+)?|mass", 100),
    (r"column", 95),
    (r"ring", 92),
    (r"barge", 91),
    (r"roof_conical", 90),
    (r"flue(\..+)?", 89),
    (r"roof", 88),
    (r"roof_glass|lantern\.roof", 87),
    (r"skylight\d*\.frame", 86),
    (r"skylight(\d*\.glass)?", 85),
    (r"header", 81),
    (r"member", 79),
    (r"lantern\.header", 78),
    (r"sill", 75),
    (r"lantern\.post", 74),
    (r"door_frame|frame", 70),
    (r"rafter\.(hip|mid)", 65),
    (r"rafter\.cone", 64),
    (r"blocking", 60),
    (r"fascia", 55),
    (r"frieze", 54),
    (r"end_wall\d*", 50),
    (r"deck(\..+)?", 45),
    (r"trellis\.bracket", 40),
    (r"trellis\.slats", 39),
    (r"door|pane|lantern\.glass", 30),
]
DEFAULT_RANK = 50
LINK_HEADER_RANK = 80  # a link's header butts into the pavilion's
# Glass set into a frame, post or column runs into its rebate: hidden either
# way, so it is left whole (and its shared mesh shared).
GLASS = {"door", "pane", "lantern.glass"}
SET_INTO = {"door_frame", "frame", "column", "lantern.post", "lantern.header", "header", "sill", "member"}
# kinds that meet a neighbouring pavilion's on the midway line
MIDWAY = {"roof_conical", "barge", "rafter.cone", "rafter.hip", "rafter.mid", "fascia", "frieze", "blocking", "trellis.bracket", "trellis.slats"}


def kind_of(pid: str) -> str:
    rest = pid.split(".", 1)[1] if "." in pid else pid
    return re.sub(r"(\.[sv]?\d+)+$", "", rest)


def rank_of(p: Placement) -> int:
    k = kind_of(p.id)
    for pattern, rank in RANKS:
        if re.fullmatch(pattern, k):
            if k == "header" and p.element.startswith("link"):
                return LINK_HEADER_RANK
            return rank
    return DEFAULT_RANK


@dataclass
class _Piece:
    index: int
    placement: Placement
    rank: int
    kind: str
    solid: mf.Manifold
    lo: np.ndarray
    hi: np.ndarray
    plan: np.ndarray  # world plan points, for the midway cuts
    cutters: list[int] = field(default_factory=list)
    midway: list[tuple[np.ndarray, float, np.ndarray]] = field(default_factory=list)


def _world(model: Model, p: Placement) -> tuple[np.ndarray, list[tuple[int, int, int]], list[int]]:
    comp = model.components[p.component]
    m = np.array(p.matrix, float)
    v = np.array(comp.mesh.verts, float) @ m[:3, :3].T + m[:3, 3]
    tris, slots = [], []
    for f, s in zip(comp.mesh.faces, comp.mesh.face_mat or [0] * len(comp.mesh.faces)):
        for i in range(1, len(f) - 1):
            tris.append((f[0], f[i], f[i + 1]))
            slots.append(s)
    return v, tris, slots


def _solid(v: np.ndarray, tris, face_ids) -> mf.Manifold:
    # weld coincident vertices so that separately built faces share edges
    key = np.round(v, 7)
    uniq, inverse = np.unique(key, axis=0, return_inverse=True)
    t = inverse.reshape(-1)[np.array(tris, np.int64)]
    keep = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    mesh = mf.Mesh64(np.ascontiguousarray(uniq, float), np.ascontiguousarray(t[keep], np.uint64), face_id=np.ascontiguousarray(np.array(face_ids, np.uint64)[keep]))
    return mf.Manifold(mesh)


def _prism(plan: np.ndarray, lo: float, hi: float) -> mf.Manifold:
    """A tall prism over the convex hull of plan points."""
    hull = MultiPoint([tuple(xy) for xy in plan]).convex_hull
    ring = list(hull.exterior.coords)[:-1]
    if not hull.exterior.is_ccw:
        ring = ring[::-1]
    n = len(ring)
    v = np.array([(x, y, lo) for x, y in ring] + [(x, y, hi) for x, y in ring], float)
    tris = [(0, i + 1, i) for i in range(1, n - 1)] + [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    for i in range(n):
        k = (i + 1) % n
        tris += [(i, k, n + k), (i, n + k, n + i)]
    return mf.Manifold(mf.Mesh64(v, np.array(tris, np.uint64), face_id=np.full(len(tris), FOREIGN, np.uint64)))


def fit_pieces(model: Model, pavilions: dict[str, tuple[float, float]]) -> None:
    """Cut every piece that overlaps a higher-ranked one to fit round it.
    ``pavilions`` maps pavilion element ids to their centres."""
    pieces: list[_Piece] = []
    for p in model.placements:
        if p.category in ("Ground", *LOOSE) or p.element == "aw":
            continue
        v, tris, slots = _world(model, p)
        if not tris:
            continue
        i = len(pieces)
        solid = _solid(v, tris, [i * SLOTS + s for s in slots])
        if solid.status() != mf.Error.NoError or solid.is_empty():
            raise ValueError(f"{p.id}: not a closed solid ({solid.status()})")
        pieces.append(_Piece(i, p, rank_of(p), kind_of(p.id), solid, v.min(axis=0), v.max(axis=0), v[:, :2]))
    if not pieces:
        return
    lo = np.array([q.lo for q in pieces])
    hi = np.array([q.hi for q in pieces])
    z_lo, z_hi = float(lo[:, 2].min()) - 1.0, float(hi[:, 2].max()) + 1.0

    for a in pieces:
        near = np.nonzero(np.all(hi > a.lo - 1e-4, axis=1) & np.all(lo < a.hi + 1e-4, axis=1))[0]
        for j in near:
            b = pieces[j]
            if j <= a.index:
                continue
            ea, eb = a.placement.element, b.placement.element
            if ea != eb and ea in pavilions and eb in pavilions and a.kind in MIDWAY and b.kind in MIDWAY:
                if (a.solid ^ b.solid).volume() <= MIN_OVERLAP_M3:
                    continue
                ca, cb = np.array(pavilions[ea]), np.array(pavilions[eb])
                mid = (ca + cb) / 2
                n = (cb - ca) / np.linalg.norm(cb - ca)  # toward b
                a.midway.append((np.array([n[0], n[1], 0.0]), float(n @ mid), b.plan))
                b.midway.append((np.array([-n[0], -n[1], 0.0]), float(-n @ mid), a.plan))
                continue
            win, lose = (a, b) if (a.rank, -a.index) > (b.rank, -b.index) else (b, a)
            if lose.kind in GLASS and win.kind in SET_INTO:
                continue
            lose.cutters.append(win.index)

    fitted: dict[int, mf.Manifold] = {}
    report: dict[str, dict] = {}
    for q in sorted(pieces, key=lambda q: (-q.rank, q.index)):
        solid = q.solid
        cut = []
        for normal, offset, plan in q.midway:
            # the part beyond the midway line, within the neighbour's reach
            beyond = _prism(plan, z_lo, z_hi).trim_by_plane(tuple(normal), offset)
            cut.append(beyond)
        cut += [fitted[i] for i in q.cutters]
        if cut:
            before = solid.volume()
            trimmed = solid - mf.Manifold.batch_boolean(cut, mf.OpType.Add) if len(cut) > 1 else solid - cut[0]
            if before - trimmed.volume() > MIN_OVERLAP_M3:
                solid = _drop_slivers(q.solid, trimmed)
                names = sorted({pieces[i].placement.id for i in q.cutters if (q.solid ^ fitted[i]).volume() > MIN_OVERLAP_M3})
                report[q.placement.id] = {
                    "removed_m3": round(before - solid.volume(), 6),
                    "round": names,
                    **({"midway": True} if q.midway else {}),
                }
        fitted[q.index] = _flat(solid)

    _write_back(model, pieces, fitted, report)
    model.derived["fit"] = {"pieces": len(pieces), "cut": len(report), "cuts": dict(sorted(report.items()))}


def _flat(solid: mf.Manifold) -> mf.Manifold:
    """Evaluate a solid and forget how it was made, so that pieces cut by
    pieces cut by pieces do not carry ever-deeper trees of operations."""
    if solid.is_empty():
        return solid
    return mf.Manifold(solid.to_mesh64())


def _drop_slivers(original: mf.Manifold, trimmed: mf.Manifold) -> mf.Manifold:
    """Keep, for each separate part of the original piece, its largest
    remaining piece and any other that is not a sliver."""
    parts = original.decompose()
    boxes = [np.array(p.bounding_box()) for p in parts]
    groups: dict[int, list[tuple[float, mf.Manifold]]] = defaultdict(list)
    for piece in trimmed.decompose():
        vol = piece.volume()
        if vol < MIN_PIECE_M3:
            continue
        bb = np.array(piece.bounding_box())
        home = 0
        for k, box in enumerate(boxes):
            if np.all(bb[:3] >= box[:3] - 1e-5) and np.all(bb[3:] <= box[3:] + 1e-5):
                home = k
                break
        groups[home].append((vol, piece))
    keep = []
    for items in groups.values():
        items.sort(key=lambda t: -t[0])
        biggest = items[0][0]
        keep += [s for vol, s in items if vol == biggest or vol >= KEEP_FRACTION * biggest or vol >= KEEP_M3]
    if not keep:
        return mf.Manifold()
    return mf.Manifold.batch_boolean(keep, mf.OpType.Add) if len(keep) > 1 else keep[0]


def _slots(v: np.ndarray, tris: np.ndarray, fid: np.ndarray, index: int) -> np.ndarray:
    """Material slots of a fitted piece. Its own faces keep theirs; a face
    the cut made takes the slot of the nearest own face that looks the same
    way, so a notch in a roof's underside is lined like the underside."""
    own = fid // SLOTS == index
    slots = np.where(own, fid % SLOTS, 0)
    if own.all() or not own.any():
        return slots
    n = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    c = v[tris].mean(axis=1)
    oi = np.nonzero(own)[0]
    for k in np.nonzero(~own)[0]:
        d = np.linalg.norm(c[oi] - c[k], axis=1)
        alike = n[oi] @ n[k] > 0.7
        pick = oi[alike][np.argmin(d[alike])] if alike.any() else oi[np.argmin(d)]
        slots[k] = slots[pick]
    return slots


def _write_back(model: Model, pieces: list[_Piece], fitted: dict[int, mf.Manifold], report: dict[str, dict]) -> None:
    users: dict[str, int] = defaultdict(int)
    for p in model.placements:
        users[p.component] += 1
    serial: dict[str, int] = defaultdict(int)
    gone: set[str] = set()
    replaced: set[str] = set()
    for q in pieces:
        p = q.placement
        if p.id not in report:
            continue
        solid = fitted[q.index]
        if solid.is_empty():
            gone.add(p.id)
            continue
        out = solid.simplify(1e-6).to_mesh64()
        v = np.array(out.vert_properties, float)[:, :3]
        tris = np.array(out.tri_verts, np.int64)
        fid = np.array(out.face_id, np.int64)
        slots = _slots(v, tris, fid, q.index)
        m = np.array(p.matrix, float)
        inv = np.linalg.inv(m)
        local = v @ inv[:3, :3].T + inv[:3, 3]
        mesh = g.Mesh([tuple(round(float(c), 9) + 0.0 for c in row) for row in local], [tuple(int(i) for i in t) for t in tris], [int(s) for s in slots])
        comp = model.components[p.component]
        if users[p.component] == 1:
            name = comp.name
        else:
            serial[comp.name] += 1
            name = f"{comp.name}_Fit{serial[comp.name]}"
        new = type(comp)(name, comp.category, mesh, comp.material, comp.collision, comp.nanite, comp.source, comp.uv, comp.lining)
        if not g.is_closed(new.mesh) or g.volume(new.mesh) <= 0:
            raise ValueError(f"{p.id}: fitting left an open or empty solid")
        replaced.add(p.component)
        model.components[name] = new
        p.component = name
    if gone:
        replaced |= {p.component for p in model.placements if p.id in gone}
        model.placements[:] = [p for p in model.placements if p.id not in gone]
        for pid in gone:
            report[pid]["removed_whole"] = True
    used = {p.component for p in model.placements}
    for name in sorted(replaced - used):
        del model.components[name]


__all__ = ["fit_pieces", "rank_of", "kind_of", "RANKS"]
