"""The decorated rooms: the drawn furniture, how the spec places it, the
floor it stands on, and what the renders and the explorer are told."""

import copy
import math
from collections import Counter

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from shapely.geometry import Polygon
from shapely.ops import unary_union

from architectworks.geom import mesh as g
from architectworks.geom import pieces
from architectworks.resolve import resolve
from architectworks.resolve.interior import blackbody, collision
from architectworks.spec import load_spec
from architectworks.spec.model import BuildingSpec
from architectworks.units import to_metres
from tests.conftest import ROOT

HOUSE = ROOT / "projects" / "example-house" / "house.yaml"

VARIANTS = [
    ("sofa", (3.6, 0.92, 0.74), {"seats": 4, "bend": 3.2}),
    ("bench", (2.2, 0.4, 0.44), {"bend": 2.2}),
    ("bookcase", (3.0, 0.32, 0.82), {"bend": 3.2}),
    ("rug", (2.0, 2.0, 0.014), {"shape": "round"}),
    ("rug", (2.0, 1.6, 0.014), {"shape": "pebble"}),
    ("rug", (3.0, 1.4, 0.014), {"bend": 2.2}),
    ("pendant", (0.9, 0.9, 0.36), {"bar": 1.0, "drop": 1.0}),
]


@pytest.fixture(scope="module")
def raw():
    return yaml.safe_load(HOUSE.read_text())


@pytest.fixture(scope="module")
def spec():
    return load_spec(HOUSE)


@pytest.fixture(scope="module")
def house(spec):
    return resolve(spec)


@pytest.mark.parametrize("form,size,options", [(f, None, {}) for f in pieces.PIECES] + VARIANTS)
def test_every_piece_is_a_closed_solid_standing_on_the_floor(form, size, options):
    mesh = pieces.make(form, size, **options)
    _builder, roles, usual = pieces.PIECES[form]
    assert g.is_closed(mesh)
    assert g.volume(mesh) > 0
    assert sorted(set(mesh.face_mat)) == list(range(len(roles)))  # every named part is there
    assert mesh.uv is not None and [len(u) for u in mesh.uv] == [len(f) for f in mesh.faces]
    # however the faces are cut into triangles, no two are the same one: an
    # importer would drop the second
    corners = Counter(frozenset((f[i - 1], f[i], f[(i + 1) % len(f)])) for f in mesh.faces for i in range(len(f) if len(f) > 3 else 1))
    assert max(corners.values()) == 1
    lo, hi = g.bounds(mesh)
    if form != "pendant":  # which hangs
        assert lo[2] == pytest.approx(0.0, abs=2e-3)
    assert hi[2] - lo[2] < 1.6 * max((size or usual)[2], 0.02) + options.get("drop", 0.6) * (form == "pendant") + 1.0 * (form == "grand_piano")


@pytest.mark.parametrize("bend", [None, 2.2])
def test_collision_solids_are_convex_and_cover_the_piece(bend):
    mesh = pieces.make("bench", (2.2, 0.4, 0.44), **({"bend": bend} if bend else {}))
    solids = collision(mesh, bend)
    assert len(solids) > 1 if bend else len(solids) == 1
    assert all(g.is_convex(s, 1e-6) and g.volume(s) > 0 for s in solids)
    lo, hi = g.bounds(mesh)
    los, his = zip(*(g.bounds(s) for s in solids))
    assert np.allclose(np.min(los, 0), lo, atol=0.01) and np.allclose(np.max(his, 0), hi, atol=0.01)


def test_grain_follows_each_board():
    along_x = g.box(0, 2, 0, 0.1, 0, 0.05)
    along_y = g.box(5, 5.1, 0, 3, 0, 0.05)
    both = g.merge([along_x, along_y])
    top = [(f, uv) for f, uv in zip(both.faces, g.along_uvs(both)) if g.facing_up()([both.verts[i] for i in f], g.face_normal(both, f))]
    spans = sorted(max(u for u, _ in uv) - min(u for u, _ in uv) for _f, uv in top)
    assert spans == pytest.approx([2.0, 3.0])  # U runs the length of both


def test_lamp_colours():
    warm, cool = blackbody(2700), blackbody(6500)
    assert warm[0] == 1.0 and warm[0] > warm[1] > warm[2] > 0
    assert min(cool) > 0.9


def test_the_rooms_are_furnished_without_clashes(house):
    checks = [c for c in house["checks"] if c["id"].startswith("interior.")]
    assert {c["id"] for c in checks} == {f"interior.{r['id']}" for r in house["interior"]["rooms"]}
    assert [c["message"] for c in checks if c["status"] != "pass"] == []


def test_a_piece_in_the_wall_or_off_the_floor_is_reported(raw):
    d = copy.deepcopy(raw)
    room = d["interior"]["rooms"][0]
    room["items"][0]["at"] = ["6 m", "0 m"]
    bad = {c["id"]: c for c in resolve(BuildingSpec.model_validate(d))["checks"]}[f"interior.{room['id']}"]
    assert bad["status"] == "conflict"
    assert "runs" in bad["message"] or "off the floor" in bad["message"]


def test_furniture_is_its_own_category_and_marked_as_a_scheme(house):
    placed = [p for p in house["placements"] if p["category"] == "Furnishings"]
    assert len(placed) > 60
    assert all(p["element"].startswith("interior.") and p["basis"] == "assumed" for p in placed)
    comps = {c["name"]: c for c in house["components"]}
    used = {p["component"] for p in placed}
    assert len(used) < len(placed) / 1.5  # one drawing, used many times
    assert all(len(comps[n]["material_slots"]) >= 1 for n in used)


def test_lamps_hang_and_stand_in_their_rooms(house):
    rooms = {r["id"]: r for r in house["interior"]["rooms"]}
    assert {lamp["room"] for lamp in house["interior"]["lamps"]} == set(rooms)
    for lamp in house["interior"]["lamps"]:
        cx, cy, z = rooms[lamp["room"]]["center"]
        assert math.dist(lamp["at"][:2], (cx, cy)) < 3.6
        assert 0.2 < lamp["at"][2] - z < 3.0
        assert lamp["watts"] > 0 and max(lamp["color"]) == 1.0


def test_views_stand_at_eye_height(house):
    rooms = {r["id"]: r for r in house["interior"]["rooms"]}
    assert {v["room"] for v in house["interior"]["views"]} == set(rooms)
    for v in house["interior"]["views"]:
        assert 1.2 < v["eye"][2] - rooms[v["room"]]["center"][2] < 1.8


def test_potted_plants_stand_in_pots(spec, house):
    potted = [e for e in house["site"]["roof_planting"] if e["roof"].startswith("interior_")]
    assert len(potted) == sum(len(r.plants) for r in spec.interior.rooms)
    pots = [np.array(p["matrix"])[:3, 3] for p in house["placements"] if p["category"] == "Furnishings"]
    for e in potted:
        x, y, z = e["points"][0][:3]
        assert min(math.hypot(x - q[0], y - q[1]) for q in pots if z > q[2] - 1e-6) < 0.05


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda i: i["pieces"]["sofa_arc"].update(form="hammock"), "unknown form 'hammock'"),
        (lambda i: i["pieces"]["sofa_arc"].update(finish={"keyboard": "ash"}), "has no part 'keyboard'"),
        (lambda i: i["finish"].update(wood="balsa"), "unknown material 'balsa'"),
        (lambda i: i["finish"].pop("wood"), "no material for its wood"),
        (lambda i: i["rooms"][0]["items"].insert(0, {"piece": "oranges", "atop": "table"}), "not an item listed before it"),
        (lambda i: i["rooms"][0]["items"].append({"piece": "unicorn"}), "unknown piece 'unicorn'"),
        (lambda i: i["rooms"][0]["lamps"].append({"lamp": "moon", "up": "1 m", "watts": 5}), "unknown item 'moon'"),
        (lambda i: i["views"][0].update(room="attic"), "unknown room 'attic'"),
        (lambda i: i["rooms"].append(copy.deepcopy(i["rooms"][0])), "used twice"),
    ],
)
def test_mistakes_in_the_scheme_are_named(raw, change, message):
    d = copy.deepcopy(raw)
    change(d["interior"])
    with pytest.raises(ValidationError, match=message):
        BuildingSpec.model_validate(d)


def test_a_house_without_a_scheme_stays_empty(raw):
    d = copy.deepcopy(raw)
    del d["interior"]
    bare = resolve(BuildingSpec.model_validate(d))
    assert "interior" not in bare
    assert not [p for p in bare["placements"] if p["category"] == "Furnishings"]


def test_floors_are_tiled_on_top_only(house):
    comps = [c for c in house["components"] if "_Slab" in c["name"]]
    assert comps
    for c in comps:
        assert "Tile" in "".join(c["material_slots"])
        k = next(i for i, m in enumerate(c["material_slots"]) if "Tile" in m)
        verts = c["mesh"]["verts"]
        tops = {round(verts[i][2], 4) for f, s in zip(c["mesh"]["faces"], c["mesh"]["face_mat"]) if s == k for i in f}
        assert tops == {0.0}


def test_floor_patches_fill_only_what_was_open(spec, house):
    """The links between the pavilions and the music room have a floor to
    stand on, and no two slabs lie over each other."""
    ids = {p.id for p in spec.floors.patches}
    assert {"music", "link_center"} <= ids
    d = spec.model_copy(deep=True)
    d.floors.patches.append(d.floors.patches[0].model_copy(update={"id": "again"}))
    with pytest.raises(ValueError, match="floors.patches.again: the floor already covers it"):
        resolve(d)


def test_steps_climb_evenly_from_the_music_room(spec, house):
    """Three rises from its floor to the dining room's, no two differing by
    more than 2 cm, on treads you can stand on."""
    music = to_metres(spec.levels["ff_music"].elev - spec.levels[spec.datum].elev)
    comps = {c["name"]: c for c in house["components"]}
    flights = {}
    for p in house["placements"]:
        if p["id"].startswith("step."):
            b = comps[p["component"]]["bounds"]
            flights.setdefault(p["id"].split(".")[1].rsplit("_", 1)[0], []).append((p["matrix"][2][3] + b["max"][2], b["max"][1] - b["min"][1]))
    assert set(flights) == {"dining"}
    for steps in flights.values():
        risers = np.diff(sorted([music, 0.0, *(top for top, _ in steps)]))
        assert len(risers) == 3 and risers.min() > 0.12 and np.ptp(risers) < 0.02
        (_, lower), (_, upper) = sorted(steps)
        assert lower - upper > 0.25  # the lower one shows a tread beyond the upper


def test_you_can_stand_up_on_the_steps(house):
    """The roofs come low where the pavilions meet: over the drop from the
    living room, the dining roof's edge hangs at 4'-7\"."""
    comps = {c["name"]: c for c in house["components"]}
    corners = []
    for p in house["placements"]:
        mesh, m = comps[p["component"]]["mesh"], np.array(p["matrix"])
        v = np.array(mesh["verts"]) @ m[:3, :3].T + m[:3, 3]
        corners += [v[[f[0], f[i], f[i + 1]]] for f in mesh["faces"] for i in range(1, len(f) - 1)]
    tri = np.array(corners)
    a, ab, ac = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    det[np.abs(det) < 1e-12] = np.inf  # upright faces: nothing overhead

    def headroom(x, y, floor):
        dx, dy = x - a[:, 0], y - a[:, 1]
        u, v = (dx * ac[:, 1] - dy * ac[:, 0]) / det, (ab[:, 0] * dy - ab[:, 1] * dx) / det
        z = (a[:, 2] + u * ab[:, 2] + v * ac[:, 2])[(u >= 0) & (v >= 0) & (u + v <= 1) & np.isfinite(det)]
        above = z[z > floor + 0.01]
        return above.min() - floor if len(above) else math.inf

    for p in house["placements"]:
        if p["id"].startswith("step."):
            b, m = comps[p["component"]]["bounds"], np.array(p["matrix"])
            for tx in (0.25, 0.5, 0.75):
                for ty in (0.3, 0.7):
                    x, y = (m[i][3] + b["min"][i] + t * (b["max"][i] - b["min"][i]) for i, t in enumerate((tx, ty)))
                    # the tread or floor you stand on there, not the step's underside
                    floor = m[2][3] + b["max"][2]
                    room = headroom(x, y, floor)
                    assert room < 0.2 or room > 1.9, (p["id"], x, y, room)  # under 0.2 m: the next step up
    assert headroom(1.62, -10.2, 0.0) < 1.45


def test_the_ground_stays_hidden_between_floor_levels(house):
    """Where the upper floor ends over the sunken one, its edge is turned
    down to it; and the ground's outline has no hole under the music room."""
    comps = {c["name"]: c for c in house["components"]}
    (edge,) = [p for p in house["placements"] if p["id"].startswith("floor_edge.")]
    b = comps[edge["component"]]["bounds"]
    assert edge["matrix"][2][3] + b["min"][2] < -0.508 and edge["matrix"][2][3] + b["max"][2] == pytest.approx(-0.1016, abs=1e-3)
    outline = unary_union([Polygon(r) for r in house["site"]["outline"] if not Polygon(r).exterior.is_ccw])
    holes = unary_union([Polygon(r) for r in house["site"]["outline"] if Polygon(r).exterior.is_ccw])
    slab = comps["SM_EH_SlabFfMusic"]
    v = np.array(slab["mesh"]["verts"])
    floor = unary_union([Polygon(v[f][:, :2]).buffer(0) for f, k in zip(slab["mesh"]["faces"], slab["mesh"]["face_mat"]) if k == 1])
    assert floor.difference(outline).area < 1e-6 and floor.intersection(holes).area < 1e-6


def test_the_piano_keeps_its_strings_inside_its_case():
    from shapely import union_all
    from shapely.geometry import Point, Polygon

    mesh = pieces.make("grand_piano")
    brass = pieces.PIECES["grand_piano"][1].index("brass")
    height = pieces.PIECES["grand_piano"][2][2]
    # the case from above: its lacquered faces between the legs and the lid
    case = union_all([Polygon([mesh.verts[v][:2] for v in f]).buffer(1e-4) for f, m in zip(mesh.faces, mesh.face_mat) if m == 0 and all(height - 0.31 < mesh.verts[v][2] < height + 0.001 for v in f)])
    strings = {v for f, m in zip(mesh.faces, mesh.face_mat) if m == brass for v in f if mesh.verts[v][2] > height - 0.095}
    assert len(strings) > 300
    assert all(case.contains(Point(mesh.verts[v][:2])) for v in strings)
    ys = [mesh.verts[v][1] for v in strings]
    assert max(ys) - min(ys) > 0.8  # and they run the length of it


def _parts(mesh):
    """A piece taken apart again into its cushions, rails and boards."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a, b = zip(*((f[i - 1], f[i]) for f in mesh.faces for i in range(len(f))))
    n = len(mesh.verts)
    count, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    out = []
    for k in range(count):
        faces = [(f, m) for f, m in zip(mesh.faces, mesh.face_mat) if label[f[0]] == k]
        ids = np.flatnonzero(label == k)
        new = {int(i): j for j, i in enumerate(ids)}
        part = g.Mesh([mesh.verts[i] for i in ids], [tuple(new[i] for i in f) for f, _ in faces])
        out.append((faces[0][1], part))
    return out


def _recline(part):
    """How far a cushion's top lies behind its foot, in degrees from upright.
    Its own flat faces give its slope; the sitter is toward +Y."""
    p = np.array(part.verts)
    p = p - p.mean(0)
    _, _, axes = np.linalg.svd(p, full_matrices=False)
    n = axes[2] if axes[2][1] > 0 else -axes[2]  # through the thin of it, toward the sitter
    return math.degrees(math.asin(max(-1.0, min(1.0, n[2]))))


LEANING = {  # what each piece props up behind a sitter, by role, and how many
    "lounge_chair": ({"leather"}, 1),
    "sofa": ({"cloth", "pillow", "accent"}, 6),
    "bed": ({"sheet", "cover", "accent"}, 5),
}


@pytest.mark.parametrize("form,size,options", [(f, None, {}) for f in LEANING] + [("bed", (1.0, 2.0, 0.86), {})])
def test_cushions_and_pillows_lean_back_from_the_sitter(form, size, options):
    roles = pieces.PIECES[form][1]
    names, count = LEANING[form]
    if size:
        count = 3  # a single bed: two pillows and the small one
    propped = [p for m, p in _parts(pieces.make(form, size, **options)) if roles[m] in names and np.ptp(np.array(p.verts)[:, 0]) < 1.0]
    propped = [p for p in propped if 2 < abs(_recline(p)) < 60]  # not the seats, nor the sofa's own upright back
    assert len(propped) == count
    for p in propped:
        assert 8 < _recline(p) < 50


def test_the_lounge_chair_carries_its_back_in_front_of_the_rail():
    parts = _parts(pieces.make("lounge_chair"))
    back = max((np.array(p.verts) for m, p in parts if m == 1), key=lambda v: v[:, 2].max())
    rails = [np.array(p.verts) for m, p in parts if m == 0 and np.ptp(np.array(p.verts)[:, 2]) < 0.06]
    rail = max(rails, key=lambda v: v[:, 2].mean())
    y, z = rail[:, 1].mean(), rail[:, 2].mean()
    level = back[np.abs(back[:, 2] - z) < 0.03]
    assert y < level[:, 1].min() + 0.01  # the sitter's side of the rail
    assert level[:, 1].min() - rail[:, 1].max() < 0.02  # and resting on it
