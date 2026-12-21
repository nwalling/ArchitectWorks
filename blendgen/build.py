"""Build the .blend from a resolved model, export the Unreal meshes, verify.

Runs inside Blender and needs nothing beyond Blender's own Python, so either
of these works:

    blender --background --python blendgen/build.py -- out/resolved.json out/
    python blendgen/build.py out/resolved.json out/        # with the bpy wheel

The script makes no geometry decisions: every vertex arrives in resolved.json.
It lays out collections, shares mesh data between placements, attaches an
FBX exporter to each component collection, exports, then re-imports every FBX
into an empty file and checks it against the resolved model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import bpy
from mathutils import Matrix, Quaternion, Vector

SMOOTH_ANGLE_DEG = 20.0

FBX_SETTINGS = {
    # Unit scale stays 1.0 in Blender (metres). The FBX carries a unit scale
    # factor instead, so objects keep scale 1 and Unreal converts to cm.
    "apply_scale_options": "FBX_SCALE_UNITS",
    "apply_unit_scale": True,
    "global_scale": 1.0,
    "axis_forward": "-Z",
    "axis_up": "Y",
    "object_types": {"MESH"},
    "use_mesh_modifiers": True,
    "mesh_smooth_type": "FACE",
    "use_triangles": True,
    "use_tspace": False,
    "use_custom_props": False,
    "add_leaf_bones": False,
    "bake_anim": False,
    "embed_textures": False,
    # texture file names only: an absolute path into this machine's assets
    # folder means nothing where Unreal runs, and would make the FBX bytes
    # depend on where the repo is checked out
    "path_mode": "STRIP",
}
COMPONENTS = "AW_COMPONENTS"
BUILDING = "BUILDING"
ASSUMED = "ASSUMED"
REFERENCE = "REFERENCE"


def log(msg: str) -> None:
    print(f"[blendgen] {msg}", flush=True)


# ---- scene ---------------------------------------------------------------


def reset_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "METERS"
    return scene


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rubble(mat: bpy.types.Material, rgb: tuple[float, float, float]) -> None:
    """Random rubble masonry for previews: stones about 0.35 m across from a
    Voronoi pattern in world space, each a little different in tone, with
    sunken mortar joints. Unreal gets only the material slot."""
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    geo = nodes.new("ShaderNodeNewGeometry")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (2.6, 2.6, 3.4)
    links.new(geo.outputs["Position"], mapping.inputs["Vector"])
    edge = nodes.new("ShaderNodeTexVoronoi")
    edge.feature = "DISTANCE_TO_EDGE"
    edge.inputs["Scale"].default_value = 1.0
    links.new(mapping.outputs["Vector"], edge.inputs["Vector"])
    cells = nodes.new("ShaderNodeTexVoronoi")
    cells.inputs["Scale"].default_value = 1.0
    links.new(mapping.outputs["Vector"], cells.inputs["Vector"])
    joint = nodes.new("ShaderNodeMapRange")
    joint.inputs["From Min"].default_value = 0.02
    joint.inputs["From Max"].default_value = 0.07
    links.new(edge.outputs["Distance"], joint.inputs["Value"])
    # each stone a little lighter or darker than the spec colour, never another hue
    grey = nodes.new("ShaderNodeRGBToBW")
    links.new(cells.outputs["Color"], grey.inputs["Color"])
    shade = nodes.new("ShaderNodeMapRange")
    shade.inputs["To Min"].default_value = 0.72
    shade.inputs["To Max"].default_value = 1.22
    links.new(grey.outputs["Val"], shade.inputs["Value"])
    tone = nodes.new("ShaderNodeMix")
    tone.data_type = "RGBA"
    tone.blend_type = "MULTIPLY"
    tone.inputs["Factor"].default_value = 1.0
    tone.inputs["A"].default_value = (*rgb, 1.0)
    links.new(shade.outputs["Result"], tone.inputs["B"])
    stone = nodes.new("ShaderNodeMix")
    stone.data_type = "RGBA"
    stone.inputs["A"].default_value = (0.32, 0.30, 0.27, 1.0)  # mortar
    links.new(joint.outputs["Result"], stone.inputs["Factor"])
    links.new(tone.outputs["Result"], stone.inputs["B"])
    links.new(stone.outputs["Result"], bsdf.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.02
    links.new(joint.outputs["Result"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.9


def shingles(mat: bpy.types.Material, rgb: tuple[float, float, float]) -> None:
    """Composition tab shingles for previews: level courses about 5" to the
    weather (2 1/2" of height on these slopes) and 12" tabs, laid round the
    object's own origin, which for a conical roof is the pavilion's centre."""
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    tc = nodes.new("ShaderNodeTexCoord")
    xyz = nodes.new("ShaderNodeSeparateXYZ")
    links.new(tc.outputs["Object"], xyz.inputs["Vector"])
    ang = nodes.new("ShaderNodeMath")
    ang.operation = "ARCTAN2"
    links.new(xyz.outputs["Y"], ang.inputs[0])
    links.new(xyz.outputs["X"], ang.inputs[1])
    flat = nodes.new("ShaderNodeCombineXYZ")
    links.new(xyz.outputs["X"], flat.inputs["X"])
    links.new(xyz.outputs["Y"], flat.inputs["Y"])
    rad = nodes.new("ShaderNodeVectorMath")
    rad.operation = "LENGTH"
    links.new(flat.outputs["Vector"], rad.inputs[0])
    arc = nodes.new("ShaderNodeMath")
    arc.operation = "MULTIPLY"
    links.new(ang.outputs["Value"], arc.inputs[0])
    links.new(rad.outputs["Value"], arc.inputs[1])
    s_ = nodes.new("ShaderNodeMath")
    s_.operation = "MULTIPLY"
    s_.inputs[1].default_value = 0.5 / 0.305  # 12" tabs
    links.new(arc.outputs["Value"], s_.inputs[0])
    t_ = nodes.new("ShaderNodeMath")
    t_.operation = "MULTIPLY"
    t_.inputs[1].default_value = 0.25 / 0.0635  # a course every 2 1/2" of height
    links.new(xyz.outputs["Z"], t_.inputs[0])
    uv = nodes.new("ShaderNodeCombineXYZ")
    links.new(s_.outputs["Value"], uv.inputs["X"])
    links.new(t_.outputs["Value"], uv.inputs["Y"])
    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.offset_frequency = 2
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.006
    brick.inputs["Brick Width"].default_value = 0.5
    brick.inputs["Row Height"].default_value = 0.25
    brick.inputs["Color1"].default_value = (*rgb, 1.0)
    brick.inputs["Color2"].default_value = (rgb[0] * 0.78, rgb[1] * 0.78, rgb[2] * 0.78, 1.0)
    brick.inputs["Mortar"].default_value = (rgb[0] * 0.35, rgb[1] * 0.35, rgb[2] * 0.35, 1.0)
    links.new(uv.outputs["Vector"], brick.inputs["Vector"])
    links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    inv = nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    links.new(brick.outputs["Fac"], inv.inputs[1])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.5
    bump.inputs["Distance"].default_value = 0.01
    links.new(inv.outputs["Value"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.85


def textured(mat: bpy.types.Material, tex: dict, rgb: tuple[float, float, float], bsdf=None) -> None:
    """Photographic texture set (colour, normal, roughness) at real-world
    scale: the meshes' UVs are in metres, one repeat is ``tile_m``. Into
    ``bsdf``, by default the material's own."""
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = bsdf or nodes.get("Principled BSDF")
    tc = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    k = 1.0 / tex["tile_m"]
    mapping.inputs["Scale"].default_value = (k, k, k)
    turned = bool(tex.get("turned"))  # the photograph's grain runs up it: a quarter turn lays it along U
    if turned:
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.pi / 2)
    links.new(tc.outputs["UV"], mapping.inputs["Vector"])

    def image(key: str, non_color: bool):
        path = tex["maps"].get(key)
        if not path:
            return None
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(path, check_existing=True)
        if non_color:
            node.image.colorspace_settings.name = "Non-Color"
        links.new(mapping.outputs["Vector"], node.inputs["Vector"])
        return node

    diff, rough, nor = image("diff", False), image("rough", True), image("nor", True)
    colour = diff.outputs["Color"]
    if tex.get("tint", 0) > 0:
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "COLOR"
        mix.inputs["Factor"].default_value = tex["tint"]
        links.new(colour, mix.inputs["A"])
        mix.inputs["B"].default_value = (*rgb, 1.0)
        colour = mix.outputs["Result"]
    if abs(tex.get("value", 1.0) - 1.0) > 1e-6:
        val = nodes.new("ShaderNodeMix")
        val.data_type = "RGBA"
        val.blend_type = "MULTIPLY"
        val.inputs["Factor"].default_value = 1.0
        links.new(colour, val.inputs["A"])
        v = tex["value"]
        val.inputs["B"].default_value = (v, v, v, 1.0)
        colour = val.outputs["Result"]
    if tex.get("macro"):
        # one repeat of a photo is a couple of metres; from across a field
        # it averages to one flat colour. Two noises break that up: a
        # brightness swell every 30 m or so, and darker, greener patches
        # (shade, scrub, damper ground) at about the scale of a hillside.
        def noise(scale: float, lo: float, hi: float, to_lo: float, to_hi: float):
            n = nodes.new("ShaderNodeTexNoise")
            n.inputs["Scale"].default_value = scale
            links.new(tc.outputs["UV"], n.inputs["Vector"])
            r = nodes.new("ShaderNodeMapRange")
            r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = lo, hi
            r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = to_lo, to_hi
            links.new(n.outputs["Fac"], r.inputs["Value"])
            return r.outputs["Result"]

        mul = nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        links.new(colour, mul.inputs["A"])
        links.new(noise(0.035, 0.0, 1.0, 0.72, 1.15), mul.inputs["B"])
        colour = mul.outputs["Result"]
        patch = nodes.new("ShaderNodeMix")
        patch.data_type = "RGBA"
        patch.blend_type = "MULTIPLY"
        links.new(noise(0.012, 0.42, 0.68, 0.0, 0.8), patch.inputs["Factor"])
        links.new(colour, patch.inputs["A"])
        patch.inputs["B"].default_value = (0.42, 0.46, 0.26, 1.0)
        colour = patch.outputs["Result"]
    links.new(colour, bsdf.inputs["Base Color"])
    if rough is not None:
        links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])
    normal = None
    if nor is not None:
        nmap = nodes.new("ShaderNodeNormalMap")
        if turned:
            # the slopes turn with the picture: (x, y) becomes (y, -x)
            sep, inv, comb = nodes.new("ShaderNodeSeparateColor"), nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeCombineColor")
            inv.operation = "SUBTRACT"
            inv.inputs[0].default_value = 1.0
            links.new(nor.outputs["Color"], sep.inputs["Color"])
            links.new(sep.outputs["Red"], inv.inputs[1])
            links.new(sep.outputs["Green"], comb.inputs["Red"])
            links.new(inv.outputs["Value"], comb.inputs["Green"])
            links.new(sep.outputs["Blue"], comb.inputs["Blue"])
            links.new(comb.outputs["Color"], nmap.inputs["Color"])
        else:
            links.new(nor.outputs["Color"], nmap.inputs["Color"])
        normal = nmap.outputs["Normal"]
    disp = image("disp", True) if tex.get("relief_m") else None
    if disp is not None:
        # the joints and courses catch the low sun: bump from the height map,
        # on top of the photo's own normal map
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = tex["relief_m"]
        bump.inputs["Strength"].default_value = 1.0
        links.new(disp.outputs["Color"], bump.inputs["Height"])
        if normal is not None:
            links.new(normal, bump.inputs["Normal"])
        normal = bump.outputs["Normal"]
    if normal is not None:
        links.new(normal, bsdf.inputs["Normal"])


def make_materials(materials: dict, assets: dict | None = None) -> dict[str, bpy.types.Material]:
    """Photographic textures where they have been fetched, else a procedural
    pattern where the spec names one, else flat colour. Spec colours are
    sRGB; Blender wants linear."""
    out = {}
    tex_for = (assets or {}).get("materials", {})
    for name, m in materials.items():
        mat = bpy.data.materials.new(name)
        r, g, b = (srgb_to_linear(c) for c in m["color"][:3])
        a = m["color"][3]
        mat.diffuse_color = (r, g, b, a)
        try:
            mat.use_nodes = True
        except AttributeError:
            pass
        bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
        clear = m.get("transmission", 0.0) > 0.0
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
            bsdf.inputs["Roughness"].default_value = m.get("roughness", 0.15 if m["translucent"] else 0.7)
            bsdf.inputs["Metallic"].default_value = m.get("metallic", 0.0)
            if m.get("glow"):
                bsdf.inputs["Emission Color"].default_value = (r, g, b, 1.0)
                bsdf.inputs["Emission Strength"].default_value = m["glow"]
            if clear:
                # real glass: it refracts and reflects by Fresnel, instead of
                # fading by opacity (which is what Unreal's translucent gets)
                for name_ in ("Transmission Weight", "Transmission"):
                    if name_ in bsdf.inputs:
                        bsdf.inputs[name_].default_value = m["transmission"]
                        break
                bsdf.inputs["IOR"].default_value = m.get("ior", 1.5)
            elif m["translucent"]:
                bsdf.inputs["Alpha"].default_value = a
            pattern = {"rubble": rubble, "shingles": shingles}.get(m.get("pattern"))
            if name in tex_for:
                try:
                    textured(mat, tex_for[name], (r, g, b))
                    pattern = None
                except (KeyError, AttributeError, RuntimeError) as err:
                    log(f"warning: texture for {name} not applied: {err}")
            if pattern is not None:
                try:
                    pattern(mat, (r, g, b))
                except (KeyError, AttributeError, RuntimeError) as err:  # node names differ between Blender versions
                    log(f"warning: no {m['pattern']} pattern for {name}: {err}")
        if m["translucent"] and not clear:
            for attr, value in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
                try:
                    setattr(mat, attr, value)
                    break
                except (AttributeError, TypeError):
                    continue
        out[name] = mat
    return out


def new_collection(name: str, parent: bpy.types.Collection) -> bpy.types.Collection:
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c


def build_mesh(name: str, data: dict, materials: list[bpy.types.Material] | None) -> bpy.types.Mesh:
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in data["verts"]], [], [tuple(f) for f in data["faces"]])
    if materials:
        for mat in materials:
            me.materials.append(mat)
        me.polygons.foreach_set("material_index", data["face_mat"])
    if "uv" in data:
        layer = me.uv_layers.new(name="UVMap")
        flat = [c for face in data["uv"] for uv in face for c in uv]
        layer.data.foreach_set("uv", flat)
    # curved things (rings, domes, cones, round walls) shade round; corners
    # sharper than this stay crisp (the glass hips meet at 29 degrees)
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(SMOOTH_ANGLE_DEG))
    if me.validate(clean_customdata=False):
        log(f"warning: mesh {name} needed cleanup")
    me.update()
    return me


def add_exporter(coll: bpy.types.Collection, rel_path: str) -> None:
    ex = coll.exporters.new("IO_FH_fbx", name="Unreal FBX")
    ex.filepath = rel_path
    props = ex.export_properties
    for key, value in FBX_SETTINGS.items():
        try:
            setattr(props, key, value)
        except (AttributeError, TypeError) as err:
            log(f"warning: FBX setting {key} not applied: {err}")


def build(resolved: dict, out_dir: str, assets: dict | None = None) -> dict:
    scene = reset_scene()
    mats = make_materials(resolved["materials"], assets)

    comp_root = new_collection(COMPONENTS, scene.collection)
    building = new_collection(BUILDING, scene.collection)
    cat_colls = {c: new_collection(c, building) for c in resolved["categories"]}
    assumed = new_collection(ASSUMED, scene.collection)

    meshes = {}
    for comp in resolved["components"]:
        name = comp["name"]
        coll = new_collection(name, comp_root)
        me = build_mesh(name, comp["mesh"], [mats[m] for m in comp["material_slots"]])
        meshes[name] = me
        master = bpy.data.objects.new(name, me)
        coll.objects.link(master)
        for i, hull in enumerate(comp["collision"]):
            hm = build_mesh(f"UCX_{name}_{i:02d}", hull, None)
            ho = bpy.data.objects.new(f"UCX_{name}_{i:02d}", hm)
            ho.display_type = "WIRE"
            ho.hide_render = True
            coll.objects.link(ho)
        add_exporter(coll, f"//unreal/meshes/{name}.fbx")
        # Hidden from the viewport and renders, but not excluded from the view
        # layer: File > Export All Collections skips excluded collections.
        coll.hide_viewport = True
        coll.hide_render = True
        coll["aw_component"] = name
    comp_root.hide_render = True

    for p in resolved["placements"]:
        ob = bpy.data.objects.new(p["id"], meshes[p["component"]])
        ob.matrix_world = Matrix(p["matrix"])
        cat_colls[p["category"]].objects.link(ob)
        if p["basis"] == "assumed":
            assumed.objects.link(ob)
        ob["aw_element"] = p["element"]
        ob["aw_component"] = p["component"]
        ob["aw_basis"] = p["basis"]
        ob["aw_confidence"] = p["confidence"]
        ob["aw_source"] = json.dumps(p["source"], sort_keys=True)

    refs = resolved.get("references", [])
    if refs:
        ref_coll = new_collection(REFERENCE, scene.collection)
        ref_coll.hide_render = True
        for ref in refs:
            add_reference_plane(ref_coll, ref)

    scene["aw_building"] = resolved["building"]["id"]
    scene["aw_generator"] = resolved["generator"]
    path = os.path.join(out_dir, "generated.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, relative_remap=True)
    log(f"saved {path}")
    return {"blend": path, "objects": len(resolved["placements"]), "components": len(resolved["components"])}


def add_reference_plane(coll: bpy.types.Collection, ref: dict) -> None:
    """A straightened sheet lying under the model at true scale."""
    (x0, y0), (x1, y1), z = ref["min"], ref["max"], ref["z"]
    me = bpy.data.meshes.new(f"REF_{ref['sheet']}")
    me.from_pydata([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [], [(0, 1, 2, 3)])
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
    mat = bpy.data.materials.new(f"REF_{ref['sheet']}")
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    nodes = mat.node_tree.nodes
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(ref["image"], check_existing=True)
    bsdf = nodes.get("Principled BSDF")
    if bsdf is not None:
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    me.materials.append(mat)
    ob = bpy.data.objects.new(f"REF_{ref['sheet']}", me)
    ob.hide_select = True
    ob["aw_reference"] = ref["sheet"]
    coll.objects.link(ob)


# ---- export ----------------------------------------------------------------


def sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def export_meshes(resolved: dict, out_dir: str) -> dict:
    mesh_dir = os.path.join(out_dir, "unreal", "meshes")
    os.makedirs(mesh_dir, exist_ok=True)  # the exporter does not create folders
    expected = {c["name"]: os.path.join(mesh_dir, c["name"] + ".fbx") for c in resolved["components"]}
    for f in os.listdir(mesh_dir):
        if f.endswith(".fbx"):
            os.remove(os.path.join(mesh_dir, f))
    started = time.time()
    mode = "collection_export_all"
    bpy.ops.wm.collection_export_all()
    # The operator reports FINISHED even when a write fails, so check the files.
    missing = [n for n, p in expected.items() if not os.path.isfile(p) or os.path.getmtime(p) < started - 1]
    if missing:
        log(f"Export All left {len(missing)} files unwritten; exporting those collections one by one")
        mode = "exporter_export_fallback"
        for name in missing:
            coll = bpy.data.collections[name]
            with bpy.context.temp_override(collection=coll):
                bpy.ops.collection.exporter_export(index=0)
        missing = [n for n, p in expected.items() if not os.path.isfile(p)]
    files = [
        {"component": n, "file": os.path.relpath(p, os.path.join(out_dir, "unreal")), "bytes": os.path.getsize(p), "sha1": sha1(p)}
        for n, p in expected.items()
        if os.path.isfile(p)
    ]
    return {"mode": mode, "files": files, "missing": missing, "settings": {k: sorted(v) if isinstance(v, set) else v for k, v in FBX_SETTINGS.items()}}


def export_preview_glb(resolved: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, "preview", resolved["building"]["id"] + ".glb")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for coll in bpy.data.collections[BUILDING].children:
        for ob in coll.objects:
            ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True)
    return path


def render_preview(resolved: dict, out_dir: str, samples: int) -> str:
    scene = bpy.context.scene
    pts = []
    for p in resolved["placements"]:
        if p["category"] in ("Fixtures", "Furnishings"):
            continue
        m = p["matrix"]
        pts.append((m[0][3], m[1][3], m[2][3]))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), max(ys) - min(ys), 7.7)
    target = Vector((cx, cy, 1.6))

    cam_data = bpy.data.cameras.new("PreviewCamera")
    cam_data.lens = 30
    cam = bpy.data.objects.new("PreviewCamera", cam_data)
    scene.collection.objects.link(cam)
    cam.location = target + Vector((9.0, 11.5, 4.2)) * max(1.0, 0.72 * span / 7.7)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    has_site = bpy.data.collections.get("SITE") is not None
    sun_data = bpy.data.lights.new("PreviewSun", "SUN")
    sun_data.energy = 2.2
    sun_data.angle = math.radians(3)
    if not has_site:
        sun = bpy.data.objects.new("PreviewSun", sun_data)
        sun.rotation_euler = (math.radians(48), math.radians(0), math.radians(140))
        scene.collection.objects.link(sun)

    if not has_site:
        ground = bpy.data.meshes.new("PreviewGround")
        g0 = 6 * span
        ground.from_pydata([(cx - g0, cy - g0, -0.11), (cx + g0, cy - g0, -0.11), (cx + g0, cy + g0, -0.11), (cx - g0, cy + g0, -0.11)], [], [(0, 1, 2, 3)])
        gmat = bpy.data.materials.new("PreviewGround")
        gmat.diffuse_color = (0.42, 0.40, 0.34, 1.0)
        try:
            gmat.use_nodes = True
        except AttributeError:
            pass
        bsdf = gmat.node_tree.nodes.get("Principled BSDF") if gmat.node_tree else None
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.42, 0.40, 0.34, 1.0)
        ground.materials.append(gmat)
        scene.collection.objects.link(bpy.data.objects.new("PreviewGround", ground))

        world = bpy.data.worlds.new("PreviewWorld")
        scene.world = world
        try:
            world.use_nodes = True
        except AttributeError:
            pass
        bg = world.node_tree.nodes.get("Background") if world.node_tree else None
        if bg is not None:
            bg.inputs["Color"].default_value = (0.78, 0.83, 0.88, 1.0)
            bg.inputs["Strength"].default_value = 0.45

    if has_site:
        photoreal(scene, samples)
        for ob in bpy.data.objects:
            if "handedness" in ob.name.lower():
                ob.hide_render = True  # for checking imports, not for looking at
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        try:
            scene.cycles.use_denoising = True
        except AttributeError:
            pass
    scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
    scene.render.film_transparent = False
    if not has_site:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.exposure = -0.2
    stem = os.path.join(out_dir, "preview", resolved["building"]["id"])
    # the planting keeps clear of the site cameras' lines of sight, not
    # these two: hide what stands between each and the house while it renders
    landscape = sibling("landscape") if has_site else None

    def clear_view() -> None:
        if landscape is not None:
            n = landscape.hide_in_view([((cam.location.x, cam.location.y), (cx, cy), span / 2)])
            if n:
                log(f"preview {os.path.basename(scene.render.filepath)}: {n} plants in the line of sight hidden")

    scene.render.filepath = stem + ".png"
    clear_view()
    bpy.ops.render.render(write_still=True)

    # the other side, where the stone walls are
    cam.location = target + Vector((-9.5, -11.0, 4.6)) * max(1.0, 0.72 * span / 7.7)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = stem + "-stone-side.png"
    clear_view()
    bpy.ops.render.render(write_still=True)
    if landscape is not None:
        landscape.hide_in_view()

    # straight down, orthographic, north (plan +Y) up: compare with the plan sheet
    top_data = bpy.data.cameras.new("PreviewTop")
    top_data.type = "ORTHO"
    top_data.ortho_scale = span * 1.35
    top = bpy.data.objects.new("PreviewTop", top_data)
    scene.collection.objects.link(top)
    top.location = (cx, cy, 40.0)
    top.rotation_euler = (0.0, 0.0, 0.0)
    scene.camera = top
    scene.render.resolution_x, scene.render.resolution_y = 1200, 1200
    scene.render.filepath = stem + "-top.png"
    bpy.ops.render.render(write_still=True)
    return stem + ".png"


def photoreal(scene, samples: int, exposure: float | None = None) -> None:
    """Cycles set up for glass, sun and sky: enough bounces for light to
    pass through two panes and back, no caustics (they only add noise),
    adaptive sampling and denoising, AgX with a little more contrast."""
    scene.render.engine = "CYCLES"
    c = scene.cycles
    c.device = "CPU"
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.015
    c.use_denoising = True
    for attr, value in (("denoiser", "OPENIMAGEDENOISE"), ("denoising_input_passes", "RGB_ALBEDO_NORMAL"), ("denoising_prefilter", "ACCURATE")):
        try:
            setattr(c, attr, value)
        except (AttributeError, TypeError):
            pass
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 12, 4, 6
    c.transmission_bounces, c.transparent_max_bounces, c.volume_bounces = 12, 32, 0
    c.caustics_reflective = c.caustics_refractive = False
    c.blur_glossy = 1.0
    c.sample_clamp_indirect = 10.0
    for vt in ("AgX", "Filmic", "Standard"):
        try:
            scene.view_settings.view_transform = vt
            break
        except TypeError:
            continue
    for look in ("AgX - Medium High Contrast", "AgX - Base Contrast", "None"):
        try:
            scene.view_settings.look = look
            break
        except TypeError:
            continue
    if exposure is not None:
        scene.view_settings.exposure = exposure


def finish(scene, haze_rgb: list[float] | None, haze: float = 0.45, depth_m: float = 2500.0) -> bool:
    """Compositing: aerial perspective (distant ground fades toward the
    sky's horizon colour, by the mist pass; the sky itself is left alone)
    and a faint bloom on the brightest glints. Returns False if this
    Blender's compositor API is not the one expected, or there is no EGL
    for it: Blender 5's compositor needs an OpenGL context even in the
    background, and without libEGL it exits mid-render (on Linux, install
    libegl1 and libegl-mesa0)."""
    import ctypes.util

    if sys.platform.startswith("linux") and ctypes.util.find_library("EGL") is None:
        log("warning: no libEGL, so no compositing finish (haze, bloom)")
        return False
    try:
        vl = scene.view_layers[0]
        vl.use_pass_mist = True
        ms = scene.world.mist_settings
        ms.start, ms.depth, ms.falloff = 30.0, depth_m, "LINEAR"
        tree = bpy.data.node_groups.new("AW_Finish", "CompositorNodeTree")
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        n, link = tree.nodes, tree.links.new
        rl = n.new("CompositorNodeRLayers")
        out = n.new("NodeGroupOutput")
        colour = rl.outputs["Image"]
        if haze_rgb:
            amount = n.new("ShaderNodeMapRange")
            amount.inputs["To Max"].default_value = haze
            link(rl.outputs["Mist"], amount.inputs["Value"])
            not_sky = n.new("ShaderNodeMath")
            not_sky.operation = "LESS_THAN"
            not_sky.inputs[1].default_value = 0.999
            link(rl.outputs["Mist"], not_sky.inputs[0])
            fac = n.new("ShaderNodeMath")
            fac.operation = "MULTIPLY"
            link(amount.outputs["Result"], fac.inputs[0])
            link(not_sky.outputs["Value"], fac.inputs[1])
            mix = n.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            link(fac.outputs["Value"], mix.inputs["Factor"])
            link(colour, mix.inputs["A"])
            mix.inputs["B"].default_value = (*haze_rgb, 1.0)
            colour = mix.outputs["Result"]
        glare = n.new("CompositorNodeGlare")
        for key, value in (("Type", "Bloom"), ("Quality", "High"), ("Threshold", 6.0), ("Strength", 0.25)):
            try:
                glare.inputs[key].default_value = value
            except (KeyError, TypeError, AttributeError):
                pass
        link(colour, glare.inputs["Image"])
        link(glare.outputs["Image"], out.inputs[0])
        scene.compositing_node_group = tree
        scene.render.use_compositing = True
        return True
    except (AttributeError, KeyError, TypeError, RuntimeError) as err:
        log(f"warning: no compositing finish: {err}")
        return False


def light_through_paper(resolved: dict) -> int:
    """Paper lanterns let the lamp inside them out."""
    paper = {c["name"] for c in resolved["components"] if (c.get("source") or {}).get("type") == "paper_lantern"}
    n = 0
    for p in resolved["placements"]:
        ob = bpy.data.objects.get(p["id"]) if p["component"] in paper else None
        if ob is not None:
            ob.visible_shadow = False
            n += 1
    return n


def clear_panes(resolved: dict) -> int:
    """Lets daylight through the glass. Cycles bends every ray at a pane and
    so, without caustics, the sun and most of the sky would stop there; as
    window glass is thin and flat, shadow rays and bounced light go straight
    through instead (tinted by it), while the eye still sees reflections.
    Called once the exports are done: they read the plain material."""
    n = 0
    for name, m in resolved["materials"].items():
        mat = bpy.data.materials.get(name)
        if not m.get("transmission") or mat is None or mat.node_tree is None:
            continue
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf, out = nodes.get("Principled BSDF"), nodes.get("Material Output")
        if bsdf is None or out is None:
            continue
        path, either, see = nodes.new("ShaderNodeLightPath"), nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeBsdfTransparent")
        either.operation = "MAXIMUM"
        links.new(path.outputs["Is Shadow Ray"], either.inputs[0])
        links.new(path.outputs["Is Diffuse Ray"], either.inputs[1])
        # each pane is two surfaces: the square root of the tint at each
        see.inputs["Color"].default_value = (*(math.sqrt(srgb_to_linear(c)) for c in m["color"][:3]), 1.0)
        mix = nodes.new("ShaderNodeMixShader")
        links.new(either.outputs["Value"], mix.inputs[0])
        links.new(bsdf.outputs[0], mix.inputs[1])
        links.new(see.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], out.inputs["Surface"])
        n += 1
    return n


def interior_lights(resolved: dict) -> int:
    """The lamps of the spec's interior, lit; without one, a warm ceiling light under each pavilion's dome: late afternoon,
    someone is home. 2900 K, a little below the ring."""
    lamps = (resolved.get("interior") or {}).get("lamps") or []
    for i, spec_lamp in enumerate(lamps):
        lamp = bpy.data.lights.new(f"Lamp_{spec_lamp['room']}_{i}", "POINT")
        lamp.energy = spec_lamp["watts"]
        lamp.color = spec_lamp["color"]
        lamp.shadow_soft_size = spec_lamp["radius_m"]
        ob = bpy.data.objects.new(lamp.name, lamp)
        ob.location = spec_lamp["at"]
        bpy.context.scene.collection.objects.link(ob)
    if lamps:
        return len(lamps)
    comps = {c["name"] for c in resolved["components"] if "SkylightDome" in c["name"]}
    n = 0
    for p in resolved["placements"]:
        if p["component"] not in comps:
            continue
        x, y, z = (p["matrix"][i][3] for i in range(3))
        lamp = bpy.data.lights.new(f"Interior_{p['id']}", "AREA")
        lamp.shape = "DISK"
        lamp.size = 1.2
        lamp.energy = 25.0  # daylight still wins: from outside the rooms read darker than the hill, as they photograph
        lamp.color = (1.0, 0.71, 0.43)
        ob = bpy.data.objects.new(lamp.name, lamp)
        ob.location = (x, y, z - 1.0)
        bpy.context.scene.collection.objects.link(ob)
        n += 1
    return n


SITE_SHOTS = {
    # name: (plan direction from the building, distance in building spans,
    #        eye height m, aim height m, lens mm). The first two stand back
    #        from the faces the drawn elevations show; the last looks down.
    "site-southwest": ((1.0, 0.25), 1.45, 1.7, 2.6, 32),
    "site-northwest": ((-0.25, -1.0), 1.45, 1.7, 2.4, 32),
    "site-aerial": ((0.9, -0.8), 1.9, 16.0, 1.0, 30),
    # from above the north side, over the roofs and down to the sea (due
    # south at the Big Sur site, 300-400 m off): aimed 150 m past the house
    "site-ocean": ((-0.6, -0.8), 1.5, 24.0, -40.0, 24, 150.0),
    # standing in the garden on the south side, where the pad is widest:
    # the beds in front, the house behind them
    "site-garden": ((0.6, 0.8), 0.78, 1.5, 1.0, 24),
}


SITE_PHOTOS: list[dict] = []  # the site's photographs (resolved), each with the camera that took it


def photo_lens(ph: dict) -> float:
    """Focal length (mm, on a 36 mm wide sensor) for the photograph's angle
    of view across its width."""
    return 18.0 / math.tan(math.radians(ph["fov_deg"]) / 2.0)


def photo_rotation(ph: dict) -> Quaternion:
    """The camera's turn: looking along the heading, tilted up by the
    pitch, then turned about the line of sight by the roll (counter-
    clockwise as the photographer sees it, which is +Z, behind the lens)."""
    dx, dy = ph["direction"]
    p = math.radians(ph["pitch_deg"])
    d = Vector((dx * math.cos(p), dy * math.cos(p), math.sin(p)))
    return d.to_track_quat("-Z", "Y") @ Quaternion((0.0, 0.0, 1.0), math.radians(ph["roll_deg"]))


def site_cameras() -> dict[str, tuple[Vector, Vector, float, float]]:
    """name -> (location, target, lens, half the building's span), from the
    built geometry; then a camera for each site photograph, standing where
    it was taken (its target 30 m along the line of sight)."""
    corners = building_corners()
    xs, ys = [c.x for c in corners], [c.y for c in corners]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    # on real ground the cameras stand on it (once it is built)
    import numpy as np

    T = getattr(sys.modules.get("aw_landscape"), "LAST_TERRAIN", None)
    out = {}
    for name, ((dx, dy), dist_f, eye_h, target_h, lens, *beyond) in SITE_SHOTS.items():
        d = Vector((dx, dy, 0.0)).normalized()
        target = Vector((cx, cy, target_h)) - d * (beyond[0] if beyond else 0.0)
        loc = Vector((cx, cy, target_h)) + d * (span * dist_f)
        loc.z = eye_h
        if T is not None and hasattr(T, "G"):
            ground = float(T.height(np.array([loc.x]), np.array([loc.y]))[0])
            loc.z = ground + (eye_h if eye_h < 5.0 else eye_h * 0.75)
            # downhill of the house the slope can hide it: stand higher
            # (a rock, a deck, a ladder) until the line to the target clears
            # the ground by half a metre
            t = np.linspace(0.02, 0.96, 80)
            g = T.height(loc.x + t * (target.x - loc.x), loc.y + t * (target.y - loc.y))
            loc.z = max(loc.z, float(np.max((g + 0.5 - t * target.z) / (1.0 - t))))
        out[name] = (loc, target, lens, span / 2)
    for ph in SITE_PHOTOS:
        x, y = ph["at"]
        ground = float(T.height(np.array([x]), np.array([y]))[0]) if T is not None and hasattr(T, "G") else 0.0
        loc = Vector((x, y, ground + ph["eye_m"]))
        look = photo_rotation(ph) @ Vector((0.0, 0.0, -1.0))
        out[ph["name"]] = (loc, loc + look * 30.0, photo_lens(ph), span / 2)
    return out


def place_site_cameras() -> dict:
    """The site shots as cameras in the .blend (collection VIEWS), the
    south-west one active, so the file opens on a view worth rendering (F12)
    and walking from (View > Navigation > Walk)."""
    scene = bpy.context.scene
    coll = bpy.data.collections.get("VIEWS")
    if coll is None:
        coll = bpy.data.collections.new("VIEWS")
        scene.collection.children.link(coll)
    out = {}
    for name, (loc, target, lens, _) in site_cameras().items():
        cam = bpy.data.objects.get(name)
        if cam is None:
            cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
            coll.objects.link(cam)
        cam.data.lens = lens
        cam.data.clip_end = 50_000.0  # the far survey is 6 km out, the sea's horizon farther
        cam.location = loc
        cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        ph = next((p for p in SITE_PHOTOS if p["name"] == name), None)
        if ph is not None:
            cam.data.sensor_fit = "HORIZONTAL"
            cam.data.sensor_width = 36.0
            cam.rotation_euler = photo_rotation(ph).to_euler()
            cam["aw_photo"] = ph.get("file", "")
        out[name] = cam
    if out:
        scene.camera = out.get("site-southwest") or next(iter(out.values()))
    return out


def render_site_shots(resolved: dict, out_dir: str, samples: int) -> list[str]:
    """Eye-level shots from the two elevation sides and an aerial view over
    the site, in the site's sky and sun."""
    scene = bpy.context.scene
    scene.render.film_transparent = False
    photoreal(scene, samples)
    scene.render.resolution_x, scene.render.resolution_y = 1800, 1050
    for ob in bpy.data.objects:
        if "handedness" in ob.name.lower():
            ob.hide_render = True
    out = []
    for name, cam in place_site_cameras().items():
        scene.camera = cam
        ph = next((p for p in SITE_PHOTOS if p["name"] == name), None)
        w, h = 1800, 1050
        if ph is not None and ph.get("size"):
            # the photograph's own shape, so the two can be laid side by side
            pw, ph_h = ph["size"]
            w, h = 1400, int(round(1400 * ph_h / pw))
        scene.render.resolution_x, scene.render.resolution_y = w, h
        path = os.path.join(out_dir, "preview", name + ".png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        out.append(os.path.relpath(path, out_dir))
    scene.render.resolution_x, scene.render.resolution_y = 1800, 1050
    return out


def interior_cameras(resolved: dict) -> dict[str, dict]:
    """name -> the spec's indoor view, with its camera in collection VIEWS."""
    views = (resolved.get("interior") or {}).get("views") or []
    if not views:
        return {}
    scene = bpy.context.scene
    coll = bpy.data.collections.get("VIEWS")
    if coll is None:
        coll = bpy.data.collections.new("VIEWS")
        scene.collection.children.link(coll)
    out = {}
    for v in views:
        name = f"inside-{v['id']}"
        cam = bpy.data.objects.get(name)
        if cam is None:
            cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
            coll.objects.link(cam)
        cam.data.lens = v["lens_mm"]
        cam.data.clip_start, cam.data.clip_end = 0.03, 50_000.0
        eye, target = Vector(v["eye"]), Vector(v["target"])
        cam.location = eye
        # upright, as an architectural photograph is: the camera level, the
        # picture shifted up or down to its subject
        flat = Vector((target.x - eye.x, target.y - eye.y, 0.0))
        cam.rotation_euler = flat.to_track_quat("-Z", "Y").to_euler()
        cam.data.shift_y = (target.z - eye.z) / flat.length * v["lens_mm"] / cam.data.sensor_width
        cam["aw_exposure"] = v["exposure"]
        out[name] = v
    return out


def render_interiors(resolved: dict, out_dir: str, samples: int) -> list[str]:
    """The spec's indoor views, exposed for the rooms."""
    scene = bpy.context.scene
    views = interior_cameras(resolved)
    if not views:
        return []
    scene.render.film_transparent = False
    photoreal(scene, samples)
    before = scene.view_settings.exposure
    scene.render.resolution_x, scene.render.resolution_y = 1800, 1200
    out = []
    for name, v in views.items():
        scene.camera = bpy.data.objects[name]
        scene.view_settings.exposure = before + v["exposure"]
        path = os.path.join(out_dir, "preview", name + ".png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        out.append(os.path.relpath(path, out_dir))
    scene.view_settings.exposure = before
    scene.render.resolution_x, scene.render.resolution_y = 1800, 1050
    return out


AXES = {"+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0), "+Y": (0.0, 1.0, 0.0), "-Y": (0.0, -1.0, 0.0)}


def building_corners() -> list[Vector]:
    out = []
    for coll in bpy.data.collections[BUILDING].children:
        for ob in coll.objects:
            if ob.type == "MESH" and "handedness" not in ob.name.lower():
                out.extend(ob.matrix_world @ Vector(c) for c in ob.bound_box)
    return out


def render_elevations(resolved: dict, out_dir: str, looking: list[str], samples: int, width_px: int = 1800) -> list[dict]:
    """Orthographic elevations, one per viewing direction, on a transparent
    background. Each comes with the mapping from its pixels to plan and
    height (metres), so a drawn elevation can be laid over it."""
    scene = bpy.context.scene
    ground = bpy.data.objects.get("PreviewGround")
    if ground is not None:
        ground.hide_render = True
    test_pieces = [ob for ob in bpy.data.objects if "handedness" in ob.name.lower()]
    site = bpy.data.collections.get("SITE")
    if site is not None:
        test_pieces += list(site.objects)
    for ob in test_pieces:
        ob.hide_render = True
    scene.render.film_transparent = True
    scene.cycles.samples = max(16, samples // 2)
    corners = building_corners()
    out = []
    for key in looking:
        L = Vector(AXES[key])
        H = L.cross(Vector((0.0, 0.0, 1.0)))
        hs = [c.dot(H) for c in corners]
        zs = [c.z for c in corners]
        ds = [c.dot(L) for c in corners]
        pad = 1.0
        h0, h1 = min(hs) - pad, max(hs) + pad
        z0, z1 = min(zs) - pad, max(zs) + pad
        ppm = width_px / (h1 - h0)
        res_y = int(round((z1 - z0) * ppm))
        z0 = z1 - res_y / ppm
        data = bpy.data.cameras.new(f"Elevation{key}")
        data.type = "ORTHO"
        data.sensor_fit = "HORIZONTAL"
        data.ortho_scale = h1 - h0
        data.clip_end = 1000.0
        cam = bpy.data.objects.new(f"Elevation{key}", data)
        scene.collection.objects.link(cam)
        centre = H * ((h0 + h1) / 2) + Vector((0.0, 0.0, (z0 + z1) / 2)) + L * (min(ds) - 50.0)
        cam.location = centre
        cam.rotation_euler = L.to_track_quat("-Z", "Y").to_euler()
        scene.camera = cam
        scene.render.resolution_x, scene.render.resolution_y = width_px, res_y
        name = f"elevation-looking{key.replace('+', 'p').replace('-', 'm')}.png"
        scene.render.filepath = os.path.join(out_dir, "preview", name)
        bpy.ops.render.render(write_still=True)
        out.append({"looking": key, "file": os.path.join("preview", name), "h_axis": [H.x, H.y, H.z], "h0_m": h0, "z_top_m": z1, "px_per_m": ppm, "size": [width_px, res_y]})
    scene.render.film_transparent = False
    if ground is not None:
        ground.hide_render = False
    for ob in test_pieces:
        ob.hide_render = False
    return out


# ---- verification -------------------------------------------------------------


def fbx_global_settings(path: str) -> dict:
    """Read the FBX header the way an importer sees it."""
    try:
        from io_scene_fbx import parse_fbx
    except ImportError:
        return {}
    root, _version = parse_fbx.parse(path)
    out = {}
    for elem in root.elems:
        if elem.id != b"GlobalSettings":
            continue
        for sub in elem.elems:
            if sub.id != b"Properties70":
                continue
            for p in sub.elems:
                key = p.props[0].decode() if isinstance(p.props[0], bytes) else str(p.props[0])
                if key in {"UpAxis", "UpAxisSign", "FrontAxis", "FrontAxisSign", "CoordAxis", "CoordAxisSign", "UnitScaleFactor", "OriginalUnitScaleFactor"}:
                    out[key] = p.props[4]
    return out


def verify(resolved: dict, out_dir: str, tol: float = 1e-4) -> dict:
    results = []
    for comp in resolved["components"]:
        name = comp["name"]
        path = os.path.join(out_dir, "unreal", "meshes", name + ".fbx")
        res = {"component": name, "ok": False}
        results.append(res)
        if not os.path.isfile(path):
            res["error"] = "file missing"
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.fbx_import(filepath=path)
        objs = {o.name: o for o in bpy.data.objects}
        main = objs.get(name)
        ucx = sorted(n for n in objs if n.startswith(f"UCX_{name}_"))
        if main is None:
            res["error"] = f"no object named {name}; found {sorted(objs)}"
            continue
        world = [main.matrix_world @ v.co for v in main.data.vertices]
        bmin = [min(v[i] for v in world) for i in range(3)]
        bmax = [max(v[i] for v in world) for i in range(3)]
        dmin = max(abs(a - b) for a, b in zip(bmin, comp["bounds"]["min"]))
        dmax = max(abs(a - b) for a, b in zip(bmax, comp["bounds"]["max"]))
        main.data.calc_loop_triangles()
        tris = len(main.data.loop_triangles)
        slots = [m.name for m in main.data.materials if m]
        res.update(
            {
                "bounds_error_m": round(max(dmin, dmax), 7),
                "scale": [round(s, 6) for s in main.scale],
                "triangles": tris,
                "expected_triangles": comp["triangles"],
                "ucx": len(ucx),
                "expected_ucx": len(comp["collision"]),
                "material_slots": slots,
            }
        )
        problems = []
        if max(dmin, dmax) > tol:
            problems.append("bounds differ after re-import")
        if tris != comp["triangles"]:
            problems.append("triangle count differs")
        if len(ucx) != len(comp["collision"]):
            problems.append("collision hull count differs")
        if any(abs(s - 1.0) > 1e-6 for s in main.scale):
            problems.append("object scale is not 1")
        if not all(any(s.startswith(m) for s in slots) for m in comp["material_slots"]):
            problems.append("material slot missing")
        res["problems"] = problems
        res["ok"] = not problems
    sample = os.path.join(out_dir, "unreal", "meshes", resolved["components"][0]["name"] + ".fbx")
    return {"all_ok": all(r["ok"] for r in results), "components": results, "fbx_global_settings": fbx_global_settings(sample) if os.path.isfile(sample) else {}}


# ---- entry point ---------------------------------------------------------------


def sibling(name: str):
    """Load blendgen/<name>.py (Blender runs this file as a script, so its
    neighbours are not importable as a package)."""
    import importlib.util

    if f"aw_{name}" in sys.modules:
        return sys.modules[f"aw_{name}"]
    spec_ = importlib.util.spec_from_file_location(f"aw_{name}", os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec_)
    sys.modules[f"aw_{name}"] = mod
    spec_.loader.exec_module(mod)
    return mod


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="blendgen")
    ap.add_argument("resolved")
    ap.add_argument("out_dir")
    ap.add_argument("--preview", action="store_true", help="render a Cycles preview image")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--elevations", default="", help="also render orthographic elevations looking along these axes, e.g. -X,+Y")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--assets", default="", help="assets.json: fetched textures and plant models")
    ap.add_argument("--web", default="", help="also write what the web explorer needs into this folder")
    args = ap.parse_args(argv)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(args.resolved, encoding="utf-8") as f:
        resolved = json.load(f)

    report = {"blender": bpy.app.version_string, "generator": resolved["generator"], "background": bpy.app.background}
    assets = None
    if args.assets:
        with open(args.assets, encoding="utf-8") as f:
            assets = json.load(f)
    report["build"] = build(resolved, out_dir, assets)
    report["export"] = export_meshes(resolved, out_dir)
    report["preview_glb"] = os.path.relpath(export_preview_glb(resolved, out_dir), out_dir)
    if (args.preview or args.web) and resolved.get("site"):
        landscape = sibling("landscape")
        mats = {m.name: m for m in bpy.data.materials}
        # keep the eye-level shots' foregrounds clear of shrubs and trees
        # (the high shots only need the air round the camera clear)
        SITE_PHOTOS[:] = resolved["site"].get("photos") or []
        views = []
        for name, (loc, tgt, _, half) in site_cameras().items():
            if name in SITE_SHOTS and SITE_SHOTS[name][2] >= 5.0:
                tgt, half = loc + (tgt - loc).normalized() * 6.0, 0.0
            views.append(((loc.x, loc.y), (tgt.x, tgt.y), half))
        report["site"] = landscape.build_site(resolved["site"], assets, mats, log, views=views, texture=textured)
        report["site"]["interior_lights"] = interior_lights(resolved)
        light_through_paper(resolved)
        report["site"]["clear_panes"] = clear_panes(resolved)
        sky = (assets or {}).get("sky") or {}
        # aerial perspective is in the ground's and sea's shaders when the sky
        # is photographed (landscape.add_haze); else by the compositor's mist
        shader_haze = bool((report["site"].get("sky") or {}).get("haze"))
        report["site"]["finish"] = finish(bpy.context.scene, None if shader_haze else (sky.get("sun") or {}).get("horizon_rgb"))
        place_site_cameras()
        interior_cameras(resolved)
        photoreal(bpy.context.scene, args.samples)
        for ob in bpy.data.objects:
            if "handedness" in ob.name.lower():
                ob.hide_render = True
        bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = 1800, 1050
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "generated.blend"), relative_remap=True)
    if args.web:
        report["web"] = sibling("webexport").export(os.path.abspath(args.web), BUILDING, site_cameras(), report.get("site"), log)
    if args.preview:
        report["preview_png"] = os.path.relpath(render_preview(resolved, out_dir, args.samples), out_dir)
        if resolved.get("site"):
            report["site_shots"] = render_site_shots(resolved, out_dir, args.samples)
            report["interior_shots"] = render_interiors(resolved, out_dir, args.samples)
        looking = [k for k in args.elevations.split(",") if k]
        if looking:
            report["elevations"] = render_elevations(resolved, out_dir, looking, args.samples)
    if not args.no_verify:
        report["verify"] = verify(resolved, out_dir)
    ok = not report["export"]["missing"] and report.get("verify", {}).get("all_ok", True)
    report["ok"] = ok
    with open(os.path.join(out_dir, "blender_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    log("report written; " + ("all checks passed" if ok else "PROBLEMS FOUND"))
    return 0 if ok else 1


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
