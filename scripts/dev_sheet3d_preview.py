"""(dev_sheet3d copy of blender/preview_fit.py: body shapes of the recipe applied, other shots: views,feet,sides,right,all)
Render a fitted outfit on a plain grey copy of the avatar's body, to check the fit without Unity.

    blender -b --python blender/preview_fit.py -- <recipe folder> <profile folder> <output folder> [size] [kinds]

kinds: comma separated subset of clothes,hair,accessory (default all).
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
recipe_dir, profile_dir, output = Path(argv[0]).resolve(), Path(argv[1]).resolve(), Path(argv[2]).resolve()
size = int(argv[3]) if len(argv) > 3 else 1400
kinds = set(argv[4].split(",")) if len(argv) > 4 else {"clothes", "hair", "accessory"}
output.mkdir(parents=True, exist_ok=True)
recipe = json.loads((recipe_dir / "recipe.json").read_text(encoding="utf-8"))
profile = json.loads((profile_dir / "unity" / "profile.json").read_text(encoding="utf-8"))
config = json.loads((profile_dir / "config.json").read_text(encoding="utf-8"))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def to_blender(points):
    """Unity (x right, y up, z forward, left-handed) -> Blender (z up, character facing -Y)."""
    return np.stack([-points[:, 0], -points[:, 2], points[:, 1]], axis=1)


def build(name, positions, triangles, normals=None, uv=None):
    mesh = bpy.data.meshes.new(name)
    triangles = triangles[:, [0, 2, 1]]
    mesh.from_pydata(to_blender(positions).tolist(), [], triangles.tolist())
    mesh.update()
    if uv is not None:
        layer = mesh.uv_layers.new(name="uv")
        loops = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loops)
        layer.data.foreach_set("uv", uv[loops].reshape(-1))
    if normals is not None:
        try:
            mesh.normals_split_custom_set_from_vertices(to_blender(normals).tolist())
        except Exception as error:  # noqa: BLE001
            print("normals not set:", error)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def flat_material(name, texture, blend):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    if texture is None:
        emission.inputs[0].default_value = (0.8, 0.2, 0.8, 1)
        links.new(emission.outputs[0], out.inputs[0])
        return mat
    image = nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(texture, check_existing=True)
    links.new(image.outputs["Color"], emission.inputs["Color"])
    if blend == "opaque":
        links.new(emission.outputs[0], out.inputs[0])
    else:
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        links.new(image.outputs["Alpha"], mix.inputs[0])
        links.new(transparent.outputs[0], mix.inputs[1])
        links.new(emission.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], out.inputs[0])
        for attribute, value in (("surface_render_method", "DITHERED"), ("blend_method", "HASHED")):
            try:
                setattr(mat, attribute, value)
            except (AttributeError, TypeError):
                pass
    mat.use_backface_culling = False
    return mat


# The avatar, grey.
grey = bpy.data.materials.new("grey")
grey.use_nodes = True
grey.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.55, 0.55, 0.57, 1)
grey.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
entries = {}
for entry in profile["meshes"]:
    entries.setdefault(entry["name"], entry)
for name in config["body_meshes"] + config["head_meshes"]:
    entry = entries[name]
    folder = profile_dir / "unity" / entry["folder"]
    positions = np.fromfile(folder / "baked_positions.f32", dtype=np.float32).reshape(-1, 3)
    # (dev_sheet3d) body shapes the outfit switches on (a heel height): shown on the grey body too
    wanted = {}
    for group in recipe.get("groups", []):
        for item in group.get("set_shapes", []) or []:
            if item["mesh"].split("/")[-1] == name and item["value"]:
                wanted[item["shape"]] = float(item["value"])
    if wanted:
        node = profile["nodes"][entry["node"]]
        rotation = np.array(node["matrix"], dtype=np.float64).reshape(4, 4)[:3, :3]
        index_of = {shape["name"]: i for i, shape in enumerate(entry["shapes"])}
        for shape, value in wanted.items():
            delta = np.fromfile(folder / f"shape_{index_of[shape]:03d}.f32", dtype=np.float32).reshape(-1, 3).astype(np.float64)
            positions = (positions + (delta @ rotation.T) * (value / 100.0)).astype(np.float32)
        print("BODY SHAPES", wanted)
    triangles = np.concatenate([np.fromfile(folder / f"submesh_{s}.i32", dtype=np.int32).reshape(-1, 3) for s in range(len(entry["submesh_triangles"]))])
    obj = build("avatar_" + name, positions, triangles)
    obj.data.materials.append(grey)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True

materials = {}
low, high = np.array([1e9] * 3), np.array([-1e9] * 3)
for mesh in recipe["meshes"]:
    if mesh["kind"] not in kinds:
        continue
    stem = recipe_dir / mesh["file"]
    positions = np.fromfile(f"{stem}.positions.f32", dtype=np.float32).reshape(-1, 3)
    normals = np.fromfile(f"{stem}.normals.f32", dtype=np.float32).reshape(-1, 3)
    uv = np.fromfile(f"{stem}.uv0.f32", dtype=np.float32).reshape(-1, 2)
    parts = [np.fromfile(f"{stem}.triangles_{s}.i32", dtype=np.int32).reshape(-1, 3) for s in range(len(mesh["submeshes"]))]
    for s, sub in enumerate(mesh["submeshes"]):
        if recipe["materials"].get(sub["material"], {}).get("cull") == "front":
            parts[s] = parts[s][:, [0, 2, 1]]  # shown from behind only: turn it round and cull as usual
    obj = build(mesh["name"], positions, np.concatenate(parts), normals, uv)
    start = 0
    for s, sub in enumerate(mesh["submeshes"]):
        key = sub["material"]
        if key not in materials:
            info = recipe["materials"].get(key, {})
            materials[key] = flat_material(key or "none", info.get("light"), info.get("blend", "opaque"))
            materials[key].use_backface_culling = info.get("cull", "off") != "off"
        obj.data.materials.append(materials[key])
        for polygon in obj.data.polygons[start:start + len(parts[s])]:
            polygon.material_index = s
        start += len(parts[s])
    b = to_blender(positions)
    low, high = np.minimum(low, b.min(0)), np.maximum(high, b.max(0))

for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try:
        scene.render.engine = engine
        break
    except TypeError:
        continue
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.22, 0.24, 0.27, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
scene.world = world
scene.view_settings.view_transform = "Standard"
sun_data = bpy.data.lights.new("sun", "SUN")
sun_data.energy = 2.5
sun = bpy.data.objects.new("sun", sun_data)
scene.collection.objects.link(sun)

camera_data = bpy.data.cameras.new("cam")
camera_data.type = "ORTHO"
camera = bpy.data.objects.new("cam", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
body_top = max((obj.matrix_world @ Vector(c)).z for obj in bpy.data.objects if obj.name.startswith("avatar_") for c in obj.bound_box)
height = max(body_top, float(high[2])) if high[2] > 0 else body_top


def shoot(name, yaw, centre_z, span, aspect=0.75, side=0.0, pitch=0.0):
    scene.render.resolution_y = size
    scene.render.resolution_x = int(size * aspect)
    camera_data.ortho_scale = span * max(1.0, aspect)
    angle, tilt = math.radians(yaw), math.radians(pitch)
    direction = Vector((math.sin(angle) * math.cos(tilt), -math.cos(angle) * math.cos(tilt), math.sin(tilt)))
    target = Vector((side, 0.0, centre_z))
    camera.location = target + direction * 10
    camera.rotation_euler = (math.radians(90) - tilt, 0, angle)
    sun.rotation_euler = (math.radians(55) - tilt, 0, angle + math.radians(25))
    scene.render.filepath = str(output / f"{name}.png")
    bpy.ops.render.render(write_still=True)


full = height * 1.08
shots = argv[5] if len(argv) > 5 else "brief"
if "views" in shots or shots in ("brief", "all"):
    shoot("front", 0, height / 2, full)
    shoot("back", 180, height / 2, full)
    shoot("left", 90, height / 2, full)
if "right" in shots or shots == "all":
    shoot("right", -90, height / 2, full)
if "feet" in shots or shots == "all":
    shoot("feet_front", 0, 0.10, 0.34, 1.0)
    shoot("feet_left", 90, 0.10, 0.34, 1.0)
    shoot("feet_back", 180, 0.10, 0.34, 1.0)
    shoot("feet_right", -90, 0.10, 0.34, 1.0)
    shoot("feet_34", 40, 0.10, 0.36, 1.0, pitch=20)
    shoot("feet_under", 150, 0.08, 0.36, 1.0, pitch=-35)
if "sides" in shots or shots == "all":
    shoot("upper_left", 90, height * 0.72, height * 0.50, 1.0)
    shoot("lower_left", 90, height * 0.30, height * 0.60, 1.0)
    shoot("upper_right", -90, height * 0.72, height * 0.50, 1.0)
    shoot("front_left", 40, height / 2, full)
    shoot("back_left", 140, height / 2, full)
print("PREVIEW_DONE")
