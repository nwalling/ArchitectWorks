"""What the web explorer needs from the built scene. Runs inside Blender,
after build() and the site:

    house.glb         every placement of the building, sharing meshes as
                      the .blend does; materials by name only (the
                      explorer makes them from the textures); UVs in
                      metres; each object's aw_* properties as extras
    terrain.bin       the ground's height grid (see TERRAIN below)
    scatter.bin       every planted thing (see SCATTER below)
    blender_web.json  what the rest of the web build needs to know

Coordinates in the .bin files and the JSON are Blender's (metres, +Z up);
the .glb is glTF's (+Y up: Blender's (x, y, z) is glTF's (x, z, -y)).
"""

from __future__ import annotations

import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

# terrain.bin: little-endian uint32 nx, ny; float32 xs[nx], ys[ny], z[ny][nx]
TERRAIN = "terrain.bin"
# scatter.bin: float32 records of x, y, z, turn (radians about +Z), scale, variant
SCATTER = "scatter.bin"
SCATTER_FIELDS = ["x", "y", "z", "turn", "scale", "variant"]


def _building_objects(building_coll: str) -> list:
    obs = []
    for coll in bpy.data.collections[building_coll].children:
        for ob in coll.objects:
            if ob.type != "MESH":
                continue
            if any(s.material is not None and s.material.name == "M_AW_Marker" for s in ob.material_slots):
                continue  # the handedness marker is for checking imports, not for looking at
            obs.append(ob)
    return obs


def export_house(path: str, building_coll: str) -> dict:
    obs = _building_objects(building_coll)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in obs:
        ob.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
        export_image_format="NONE",
        export_extras=True,
        export_yup=True,
        export_apply=False,
        export_animations=False,
        export_cameras=False,
        export_lights=False,
        export_vertex_color="NONE",
    )
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for ob in obs:
        for c in ob.bound_box:
            w = np.array(ob.matrix_world @ Vector(c))
            lo, hi = np.minimum(lo, w), np.maximum(hi, w)
    return {"objects": len(obs), "meshes": len({ob.data.name for ob in obs}), "bbox": [lo.round(3).tolist(), hi.round(3).tolist()], "bytes": os.path.getsize(path)}


def export_terrain(path: str, name: str = "SiteTerrain") -> dict | None:
    ob = bpy.data.objects.get(name)
    if ob is None:
        return None
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    # the grid was made row by row (numpy meshgrid order): x varies fastest
    nx = int(np.argmax(co[:, 1] != co[0, 1])) or len(co)
    ny = len(co) // nx
    xs, ys, z = co[:nx, 0], co[::nx, 1], co[:, 2].reshape(ny, nx)
    # a browser gets every line within 30 m of the building's middle (where
    # the ground drops under the floors) and every other line beyond
    keep = lambda a: np.flatnonzero((np.abs(a - (a[0] + a[-1]) / 2) < 30.0) | (np.arange(len(a)) % 2 == 0) | (np.arange(len(a)) == len(a) - 1))
    ix, iy = keep(xs), keep(ys)
    xs, ys, z = xs[ix], ys[iy], z[np.ix_(iy, ix)]
    nx, ny = len(xs), len(ys)
    with open(path, "wb") as f:
        f.write(np.array([nx, ny], "<u4").tobytes())
        for a in (xs, ys, z):
            f.write(np.asarray(a, "<f4").tobytes())
    return {"file": os.path.basename(path), "nx": nx, "ny": ny, "x": [float(xs[0]), float(xs[-1])], "y": [float(ys[0]), float(ys[-1])], "z": [float(z.min()), float(z.max())], "bytes": os.path.getsize(path)}


def _point_attr(me, name: str, n: int) -> np.ndarray:
    a = me.attributes.get(name)
    if a is None:
        return np.zeros(n)
    buf = np.empty(n, np.int32 if a.data_type == "INT" else np.float32)
    a.data.foreach_get("value", buf)
    return buf.astype(np.float64)


def export_scatter(path: str) -> list[dict]:
    """Every Plant_* point cloud, in the order planted."""
    index, chunks, offset = [], [], 0
    for ob in bpy.data.objects:
        if not ob.name.startswith("Plant_") or ob.type != "MESH":
            continue
        me = ob.data
        n = len(me.vertices)
        if n == 0:
            continue
        co = np.empty(n * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ np.array(ob.matrix_world)[:3, :3].T + np.array(ob.matrix_world)[:3, 3]
        rec = np.column_stack([co, _point_attr(me, "aw_rot", n), _point_attr(me, "aw_scale", n), _point_attr(me, "aw_variant", n)])
        chunks.append(rec.astype("<f4"))
        model = ob.get("aw_model") or ob.name[len("Plant_") :].split(".")[0]
        index.append({"model": model, "offset": offset, "count": n})
        offset += n
    with open(path, "wb") as f:
        for c in chunks:
            f.write(c.tobytes())
    return index


def export(out_dir: str, building_coll: str, cameras: dict, site_report: dict | None, log) -> dict:
    """Writes into ``out_dir``; returns what it wrote. ``cameras`` is
    {name: (location, target, lens, half_span)} in Blender coordinates."""
    os.makedirs(out_dir, exist_ok=True)
    meta = {"coordinates": "Blender: metres, +Z up; house.glb is glTF +Y up", "scatter_fields": SCATTER_FIELDS}
    # house_raw.glb: the web build compresses it into house.glb
    meta["house"] = export_house(os.path.join(out_dir, "house_raw.glb"), building_coll)
    meta["house"]["file"] = "house.glb"
    meta["terrain"] = export_terrain(os.path.join(out_dir, TERRAIN))
    if meta["terrain"] is not None:
        meta["scatter"] = {"file": SCATTER, "models": export_scatter(os.path.join(out_dir, SCATTER))}
    T = getattr(sys.modules.get("aw_landscape"), "LAST_TERRAIN", None)
    ground = (lambda p: float(T.height(np.array([p[0]]), np.array([p[1]]))[0])) if T is not None else (lambda p: 0.0)
    meta["cameras"] = {name: {"location": list(map(float, loc)), "target": list(map(float, tgt)), "lens_mm": lens, "above_ground": round(float(loc[2]) - ground(loc), 2)} for name, (loc, tgt, lens, _) in cameras.items()}
    if site_report:
        meta["sky"] = site_report.get("sky")
        meta["sun"] = site_report.get("sun")
        meta["ground"] = site_report.get("ground")  # real ground: photographs and the sea
    with open(os.path.join(out_dir, "blender_web.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    n = sum(m["count"] for m in meta.get("scatter", {}).get("models", []))
    log(f"web: house {meta['house']['objects']} objects ({meta['house']['bytes'] / 1e6:.1f} MB), terrain {meta['terrain'] and (meta['terrain']['nx'], meta['terrain']['ny'])}, {n} planted")
    return meta
