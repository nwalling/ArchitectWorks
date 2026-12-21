"""Light copies of the Poly Haven plant models, for the web explorer.

Runs inside Blender (bpy):

    python blendgen/webplants.py MODEL.blend ID OUT_DIR [--controls JSON]

The Blender renders use each model's finest level of detail: a fir there
is seven million triangles, which Cycles takes in its stride and a browser
does not. This picks the coarsest level the model ships that is still
within a budget for its kind (or thins the coarsest one down to it), swaps
the models' own shader groups for plain glTF materials built from the same
photographs, and writes

    OUT_DIR/ID.glb            one node per variant, each at the origin
    OUT_DIR/ID.json           what was chosen, sizes, which materials are foliage
    OUT_DIR/ID_imp.webp       trees and grass: each variant seen from several sides
    OUT_DIR/ID_imp_n.webp     ...and which way its surfaces face there

The two impostor sheets let the explorer draw a distant tree, or any tuft
of grass beyond the first few metres, as one card that still lights
correctly: colour (with the plant's own shade baked in) and camera-space
normals, rendered with Cycles from eight bearings for a tree and four for
a tuft of grass.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector

VERSION = 1

# Bump a kind's number when what this makes for that kind changes: the web
# build remakes only the models of that kind (trees take a while).
# A model named here has a number of its own instead.
RECIPE = {"tree": 2, "shrub": 4, "rock": 1, "grass": 2, "fir_sapling": 1, "fir_tree_01": 3}

# triangles per variant, by kind. Grass is drawn as a mesh only in the few
# metres round the camera, so it can keep the model's finest level.
BUDGET = {"tree": 80_000, "shrub": 5_000, "rock": 4_000, "grass": 2_400}
# the young fir stands in pots indoors, an arm's length away, and is nearly
# all needles: at a shrub's budget it is bare twigs
OWN_BUDGET = {"fir_sapling": 26_000}
TEXTURE_PX = {"tree": 1024, "shrub": 1024, "rock": 1024, "grass": 512}
# impostors: bearings, cell height in pixels, ambient-occlusion reach (m)
IMPOSTOR = {"tree": (8, 256, 0.6), "shrub": (4, 128, 0.15), "grass": (4, 128, 0.08)}


def log(msg: str) -> None:
    print(f"[webplants] {msg}", flush=True)


# ---- choosing a level of detail -----------------------------------------------


def tris(ob) -> int:
    return sum(len(p.vertices) - 2 for p in ob.data.polygons) if ob.type == "MESH" else 0


def thin(ob, budget: int, seed: int = 0) -> None:
    """Bring ``ob`` to about ``budget`` triangles. Leaf cards (faces whose
    material has an alpha mask) are thinned whole: a random share of the
    cards goes, and the rest grow a little to keep the crown's cover.
    Decimating them instead collapses cards into long slivers with the leaf
    texture smeared across them, which look like scaffolding in the tree.
    Wood, and whatever is still over budget, is decimated."""
    import bmesh

    leafy = {i for i, s in enumerate(ob.material_slots) if s.material and "alpha" in material_images(s.material)}
    if leafy:
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bm.faces.ensure_lookup_table()
        leaf = [f for f in bm.faces if f.material_index in leafy]
        leaf_tris = sum(len(f.verts) - 2 for f in leaf)
        wood_tris = sum(len(f.verts) - 2 for f in bm.faces) - leaf_tris
        room = max(budget - min(wood_tris, budget // 4), budget // 2)
        if leaf_tris > room:
            # cards: leaf faces joined by their edges
            seen, cards = set(), []
            for f in leaf:
                if f.index in seen:
                    continue
                seen.add(f.index)
                stack, card = [f], []
                while stack:
                    g = stack.pop()
                    card.append(g)
                    for e in g.edges:
                        for h in e.link_faces:
                            if h.index not in seen and h.material_index in leafy:
                                seen.add(h.index)
                                stack.append(h)
                cards.append(card)
            share = room / leaf_tris
            grow = min(1.7, share ** -0.3)
            rng = np.random.default_rng(seed)
            gone = []
            for card in cards:
                if rng.random() >= share:
                    gone.extend(card)
                    continue
                vs = {v for f in card for v in f.verts}
                c = sum((v.co for v in vs), Vector()) / len(vs)
                for v in vs:
                    v.co = c + (v.co - c) * grow
            bmesh.ops.delete(bm, geom=gone, context="FACES")
            bm.to_mesh(ob.data)
        bm.free()
    n = tris(ob)
    if n > budget:
        mod = ob.modifiers.new("thin", "DECIMATE")
        mod.ratio = budget / n
        bpy.context.view_layer.objects.active = ob
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier=mod.name)


def uv_layer(me) -> None:
    """Make sure the mesh has a UV layer. Some models carry their texture
    coordinates as a plain 3D vector per corner: Cycles finds them by name,
    the glTF exporter leaves them out, and every leaf card is then drawn
    whole, as a plank."""
    if len(me.uv_layers):
        return
    old = next((a for a in me.attributes if a.domain == "CORNER" and a.data_type in ("FLOAT_VECTOR", "FLOAT2") and "uv" in a.name.lower()), None)
    if old is None:
        raise SystemExit(f"{me.name}: no texture coordinates")
    name, width = old.name, 3 if old.data_type == "FLOAT_VECTOR" else 2
    uv = np.empty(len(old.data) * width, dtype=np.float32)
    old.data.foreach_get("vector", uv)
    me.attributes.remove(old)
    me.uv_layers.new(name=name).data.foreach_set("uv", uv.reshape(-1, width)[:, :2].ravel())


def lod_collections(names: list[str], mid: str) -> list[str]:
    """The model's levels, finest first: ID_LOD0, ID_LOD1, ... or ID_static."""
    lods = sorted((int(m.group(1)), n) for n in names if (m := re.fullmatch(re.escape(mid) + r"_LOD(\d+)", n)))
    if lods:
        return [n for _, n in lods]
    return [n for n in (f"{mid}_static", mid) if n in names][:1]


def image_role(name: str) -> str | None:
    stem = os.path.splitext(name)[0].lower()
    for role, keys in (("alpha", ("_alpha",)), ("normal", ("_nor_gl", "_nor_dx", "_nor")), ("rough", ("_rough",)), ("dry", ("dry_diff",)), ("diff", ("_diff", "_col"))):
        if any(k in stem for k in keys):
            return role
    return None


def material_images(mat) -> dict:
    """The photographs a material uses, by role. Where there are several of
    a role (a fir's trunk blends its own bark with a shared one), the one
    whose name shares most words with the material's."""
    words = set(re.split(r"[_.]", mat.name.lower()))
    best: dict[str, tuple[int, object]] = {}
    for n in mat.node_tree.nodes if mat.node_tree else []:
        img = getattr(n, "image", None) if n.type == "TEX_IMAGE" else None
        if img is None:
            continue
        role = image_role(img.name)
        if role is None:
            continue
        score = len(words & set(re.split(r"[_.]", os.path.splitext(img.name)[0].lower())))
        if role not in best or score > best[role][0]:
            best[role] = (score, img)
    return {r: img for r, (_, img) in best.items()}


def pixels(img, size: int) -> np.ndarray:
    """RGBA floats as stored in the file (no colour conversion), resized."""
    img = img.copy()
    img.colorspace_settings.name = "Non-Color"
    if tuple(img.size) != (size, size):
        img.scale(size, size)
    a = np.empty(size * size * 4, np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(size, size, 4)


def new_image(name: str, rgba: np.ndarray, path: str):
    h, w = rgba.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.ascontiguousarray(rgba, np.float32).ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


def web_material(mat, kind: str, controls: dict, tmp: str) -> tuple[object, dict]:
    """A plain Principled material from the original's photographs: colour
    (with the foliage mask in its alpha), a normal map, and a constant
    roughness (the mean of the roughness photo)."""
    imgs = material_images(mat)
    size = TEXTURE_PX[kind]
    name = mat.name
    mat.name = f"{name}__source"
    out = bpy.data.materials.new(name)
    nt = out.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    info = {"foliage": "alpha" in imgs, "roughness": 0.8}
    base = None
    if "diff" in imgs:
        rgba = pixels(imgs["diff"], size)
        dead = controls.get("Dead Amount")
        if dead is not None and "dry" in imgs:
            rgba[..., :3] = (1 - dead) * rgba[..., :3] + dead * pixels(imgs["dry"], size)[..., :3]
        if "alpha" in imgs:
            rgba[..., 3] = pixels(imgs["alpha"], size)[..., 0]
        else:
            rgba[..., 3] = 1.0
        base = new_image(f"{name}_basecolor", rgba, os.path.join(tmp, f"{name}_basecolor.png"))
        base.colorspace_settings.name = "sRGB"
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if info["foliage"]:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        info["color_mean"] = [round(float(v), 4) for v in rgba[..., :3][rgba[..., 3] > 0.5].mean(0)] if (rgba[..., 3] > 0.5).any() else None
    if "rough" in imgs:
        info["roughness"] = round(float(np.clip(pixels(imgs["rough"], 64)[..., 0].mean(), 0.35, 1.0)), 3)
    bsdf.inputs["Roughness"].default_value = info["roughness"]
    if "normal" in imgs:
        nor = new_image(f"{name}_normal", pixels(imgs["normal"], size), os.path.join(tmp, f"{name}_normal.png"))
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = nor
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    out.use_backface_culling = not info["foliage"]
    info["_base"] = base
    return out, info


# ---- impostors ----------------------------------------------------------------


def bake_material(src, base_img, pass_: str, ao_m: float = 0.6):
    """Emission-only stand-ins for the impostor renders: the colour (darkened
    by ambient occlusion inside the canopy) or the camera-space normal, cut
    out by the foliage mask."""
    m = bpy.data.materials.new(f"{src.name}__{pass_}")
    nt = m.node_tree
    nodes, link = nt.nodes, nt.links.new
    for n in list(nodes):
        if n.type != "OUTPUT_MATERIAL":
            nodes.remove(n)
    out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
    emit = nodes.new("ShaderNodeEmission")
    tex = None
    if base_img is not None:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = base_img
    if pass_ == "color":
        ao = nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Distance"].default_value = ao_m
        shade = nodes.new("ShaderNodeMapRange")
        shade.inputs["To Min"].default_value = 0.35
        link(ao.outputs["AO"], shade.inputs["Value"])
        mul = nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        if tex is not None:
            link(tex.outputs["Color"], mul.inputs["A"])
        else:
            mul.inputs["A"].default_value = (0.3, 0.25, 0.2, 1.0)
        link(shade.outputs["Result"], mul.inputs["B"])
        link(mul.outputs["Result"], emit.inputs["Color"])
    else:
        geo = nodes.new("ShaderNodeNewGeometry")
        flip = nodes.new("ShaderNodeVectorMath")
        flip.operation = "SCALE"
        link(geo.outputs["Normal"], flip.inputs["Vector"])
        sign = nodes.new("ShaderNodeMath")
        sign.operation = "MULTIPLY_ADD"  # 1 - 2*backfacing
        link(geo.outputs["Backfacing"], sign.inputs[0])
        sign.inputs[1].default_value = -2.0
        sign.inputs[2].default_value = 1.0
        link(sign.outputs["Value"], flip.inputs["Scale"])
        cam = nodes.new("ShaderNodeVectorTransform")
        cam.vector_type = "NORMAL"
        cam.convert_from, cam.convert_to = "WORLD", "CAMERA"
        link(flip.outputs["Vector"], cam.inputs["Vector"])
        # Blender's camera space looks down -Z; a normal map's +Z faces the viewer
        fix = nodes.new("ShaderNodeVectorMath")
        fix.operation = "MULTIPLY"
        fix.inputs[1].default_value = (1.0, 1.0, -1.0)
        link(cam.outputs["Vector"], fix.inputs[0])
        enc = nodes.new("ShaderNodeVectorMath")
        enc.operation = "MULTIPLY_ADD"
        enc.inputs[1].default_value = (0.5, 0.5, 0.5)
        enc.inputs[2].default_value = (0.5, 0.5, 0.5)
        link(fix.outputs["Vector"], enc.inputs[0])
        link(enc.outputs["Vector"], emit.inputs["Color"])
    shader = emit.outputs["Emission"]
    if tex is not None and src.get("_foliage"):
        clear = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        cut = nodes.new("ShaderNodeMath")
        cut.operation = "GREATER_THAN"
        cut.inputs[1].default_value = 0.5
        link(tex.outputs["Alpha"], cut.inputs[0])
        link(cut.outputs["Value"], mix.inputs["Fac"])
        link(clear.outputs["BSDF"], mix.inputs[1])
        link(shader, mix.inputs[2])
        shader = mix.outputs["Shader"]
    link(shader, out.inputs["Surface"])
    return m


def read_exr(path: str) -> np.ndarray:
    img = bpy.data.images.load(path)
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(h, w, 4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def dilate(rgba: np.ndarray, steps: int = 12) -> np.ndarray:
    """Spread edge colours into the clear pixels, so mipmaps of the cut-out
    do not pull in a dark fringe."""
    rgb, a = rgba[..., :3].copy(), rgba[..., 3] > 0.01
    for _ in range(steps):
        acc = np.zeros_like(rgb)
        n = np.zeros(a.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sa = np.roll(a, (dy, dx), (0, 1))
            acc += np.roll(rgb, (dy, dx), (0, 1)) * sa[..., None]
            n += sa
        grow = (~a) & (n > 0)
        rgb[grow] = acc[grow] / n[grow, None]
        a = a | grow
    out = rgba.copy()
    out[..., :3] = np.where((rgba[..., 3] > 0.01)[..., None], rgba[..., :3], rgb)
    return out


def save_webp(rgba: np.ndarray, path: str, quality: int = 90) -> None:
    # the WebP encoder rewrites the colour of fully clear pixels, which undoes
    # dilate(); a floor of 2/255 keeps it (alpha testing still cuts them)
    rgba = rgba.copy()
    rgba[..., 3] = np.maximum(rgba[..., 3], 2 / 255)
    h, w = rgba.shape[:2]
    img = bpy.data.images.new(os.path.basename(path), w, h, alpha=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.ascontiguousarray(rgba[::-1], np.float32).ravel())  # Blender rows run bottom-up
    img.filepath_raw = path
    img.file_format = "WEBP"
    try:
        img.save(quality=quality)
    except TypeError:  # older Blender: no quality argument
        img.save()
    bpy.data.images.remove(img)


def render_impostors(variants: list, mats: dict, out_base: str, tmp: str, bearings: int = 8, cell_px: int = 256) -> dict:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "16"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("impostor")
    w_m = 2.0 * max(v["radius"] for v in variants) * 1.02
    h_m = max(v["height"] for v in variants) * 1.02
    cell_h = cell_px
    cell_w = max(16, int(round(cell_h * w_m / h_m / 4)) * 4)
    scene.render.resolution_x, scene.render.resolution_y = cell_w, cell_h
    scene.render.resolution_percentage = 100
    cam = bpy.data.objects.new("impostor_cam", bpy.data.cameras.new("impostor_cam"))
    cam.data.type = "ORTHO"
    cam.data.sensor_fit = "VERTICAL"
    cam.data.ortho_scale = h_m
    cam.data.clip_start, cam.data.clip_end = 0.01, 4 * (w_m + h_m)
    scene.collection.objects.link(cam)
    scene.camera = cam
    sheets = {p: np.zeros((cell_h * len(variants), cell_w * bearings, 4), np.float32) for p in ("color", "normal")}
    for vi, v in enumerate(variants):
        ob = v["object"]
        others = [x["object"] for x in variants if x["object"] is not ob]
        for o in others:
            o.hide_render = True
        ob.hide_render = False
        originals = [s.material for s in ob.material_slots]
        for pass_ in ("color", "normal"):
            for s, m in zip(ob.material_slots, originals):
                s.material = mats[m.name][pass_] if m is not None and m.name in mats else s.material
            for k in range(bearings):
                # bearing k looks at the plant from angle k * 360 / bearings degrees round +Z
                a = 2 * math.pi * k / bearings
                d = 2 * (w_m + h_m)
                cam.location = (math.cos(a) * d, math.sin(a) * d, h_m / 2)
                cam.rotation_euler = (Vector((0, 0, h_m / 2)) - cam.location).to_track_quat("-Z", "Y").to_euler()
                path = os.path.join(tmp, f"imp_{vi}_{pass_}_{k}.exr")
                scene.render.filepath = path
                bpy.ops.render.render(write_still=True)
                px = read_exr(path)[::-1]  # top row first
                y0, x0 = vi * cell_h, k * cell_w
                sheets[pass_][y0 : y0 + cell_h, x0 : x0 + cell_w] = px
            for s, m in zip(ob.material_slots, originals):
                s.material = m
        for o in others:
            o.hide_render = False
    col, nor = sheets["color"], sheets["normal"]
    alpha = np.clip(col[..., 3], 0, 1)
    rgb = np.where(alpha[..., None] > 0, col[..., :3] / np.maximum(alpha[..., None], 1e-4), 0)  # un-premultiply
    color = np.dstack([linear_to_srgb(rgb), alpha])
    nrm = np.dstack([np.where(alpha[..., None] > 0, nor[..., :3] / np.maximum(alpha[..., None], 1e-4), 0.5), alpha])
    nrm[..., :3] = np.where(alpha[..., None] > 0, nrm[..., :3], (0.5, 0.5, 1.0))
    save_webp(dilate(color), out_base + "_imp.webp")
    save_webp(dilate(np.clip(nrm, 0, 1)), out_base + "_imp_n.webp")
    return {"color": os.path.basename(out_base) + "_imp.webp", "normal": os.path.basename(out_base) + "_imp_n.webp", "bearings": bearings, "cell_px": [cell_w, cell_h], "size_m": [round(w_m, 3), round(h_m, 3)], "rows": len(variants)}


# ---- main -----------------------------------------------------------------------


def kind_of(mid: str, objs, foliage: bool) -> str:
    """By the model's name where it says, else by its size and leaves."""
    for kind, words in (("tree", ("tree",)), ("grass", ("grass",)), ("rock", ("rock", "boulder", "stone")), ("shrub", ("shrub", "bush", "fern", "plant"))):
        if any(w in mid for w in words):
            return kind
    return classify(objs, foliage)


def classify(objs, foliage: bool) -> str:
    co = np.concatenate([np.array([v.co[:] for v in o.data.vertices]) for o in objs])
    h = float(co[:, 2].max() - min(0.0, co[:, 2].min()))
    if h > 3.5:
        return "tree"
    if not foliage:
        return "rock"
    return "grass" if h < 1.2 else "shrub"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="webplants")
    ap.add_argument("blend")
    ap.add_argument("id")
    ap.add_argument("out_dir")
    ap.add_argument("--controls", default="{}")
    args = ap.parse_args(argv)
    controls = json.loads(args.controls)
    os.makedirs(args.out_dir, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mid = args.id

    with bpy.data.libraries.load(args.blend, link=False) as (src, _):
        names = list(src.collections)
    levels = lod_collections(names, mid)
    if not levels:
        log(f"{mid}: no LOD or static collection")
        return 1
    # Load coarsest first and stop at the first level over budget: the
    # finest levels (what the Blender renders use) run to millions of
    # triangles, and there is no need to read them.
    kind, budget, chosen, colls = None, None, None, {}
    for name in reversed(levels):
        with bpy.data.libraries.load(args.blend, link=False) as (src, dst):
            dst.collections = [name]
        coll = dst.collections[0]
        colls[name] = coll
        objs = [o for o in coll.objects if o.type == "MESH"]
        if kind is None:
            foliage = any("alpha" in material_images(s.material) for o in objs for s in o.material_slots if s.material)
            # a model made here says what it is and what it may keep
            kind = coll.get("aw_kind") or kind_of(mid, objs, foliage)
            budget = int(coll.get("aw_budget") or OWN_BUDGET.get(mid) or BUDGET[kind])
        if sum(tris(o) for o in objs) / max(1, len(objs)) > budget:
            break
        chosen = name
    if chosen is None:  # even the coarsest is over budget: thin it
        chosen = levels[-1]
    variants_src = sorted((o for o in colls[chosen].objects if o.type == "MESH"), key=lambda o: o.name)

    scene = bpy.context.scene
    tmp = tempfile.mkdtemp(prefix=f"aw_web_{mid}_")
    export = bpy.data.collections.new("WEB")
    scene.collection.children.link(export)
    variants = []
    for i, o in enumerate(variants_src):
        ob = bpy.data.objects.new(f"{mid}_v{i}", o.data.copy())
        export.objects.link(ob)
        ob.matrix_world = Matrix.Identity(4)
        uv_layer(ob.data)
        n0 = tris(ob)
        if n0 > budget:
            thin(ob, budget, seed=i)
        co = np.array([v.co[:] for v in ob.data.vertices])
        variants.append({"object": ob, "source": o.name, "tris_source": n0, "tris": tris(ob), "height": float(co[:, 2].max()), "radius": float(np.hypot(co[:, 0], co[:, 1]).max())})
    for c in colls.values():  # drop the loaded levels before exporting
        for o in list(c.objects):
            bpy.data.objects.remove(o)

    web_mats, info, bake = {}, {}, {}
    for v in variants:
        for slot in v["object"].material_slots:
            m = slot.material
            if m is None:
                continue
            key = m.name.removesuffix("__source")  # web_material renames the original
            if key not in web_mats:
                web_mats[key], info[key] = web_material(m, kind, controls, tmp)
            slot.material = web_mats[key]
    for name, m in web_mats.items():
        m["_foliage"] = info[name]["foliage"]

    out_base = os.path.join(args.out_dir, mid)
    bpy.ops.object.select_all(action="DESELECT")
    for v in variants:
        v["object"].select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=out_base + ".glb",
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
        export_image_format="WEBP",
        export_image_quality=85,
        export_yup=True,
        export_apply=True,
        export_animations=False,
        export_cameras=False,
        export_lights=False,
        export_extras=False,
        export_vertex_color="NONE",
    )
    impostor = None
    if kind in IMPOSTOR:
        bearings, cell_px, ao_m = IMPOSTOR[kind]
        for name, m in web_mats.items():
            bake[name] = {p: bake_material(m, info[name]["_base"], p, ao_m) for p in ("color", "normal")}
        impostor = render_impostors(variants, bake, out_base, tmp, bearings, cell_px)
    meta = {
        "id": mid,
        "version": VERSION,
        "recipe": RECIPE.get(mid, RECIPE[kind]),
        "kind": kind,
        "level": chosen,
        "glb": os.path.basename(out_base) + ".glb",
        "bytes": os.path.getsize(out_base + ".glb"),
        "variants": [{k: (round(v[k], 3) if isinstance(v[k], float) else v[k]) for k in ("source", "tris_source", "tris", "height", "radius")} for v in variants],
        "materials": {m.name: {k: v for k, v in info[n].items() if not k.startswith("_")} for n, m in web_mats.items()},
        "impostor": impostor,
        "controls": controls,
    }
    with open(out_base + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    log(f"{mid}: {kind}, {chosen}, {len(variants)} variants, {sum(v['tris'] for v in variants)} triangles, {meta['bytes'] / 1e6:.1f} MB" + (", impostors" if impostor else ""))
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
